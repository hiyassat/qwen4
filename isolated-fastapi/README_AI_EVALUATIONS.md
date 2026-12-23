# دليل مهندس الذكاء الاصطناعي — isolated-fastapi (مرجع تكامل Node)

محرك التقييم الكامل في **`isolated-fastapi`**: OCR + استخراج معايير + تقييم Qwen + **فرز إداري + درجة مالية + درجة نهائية موزونة + حقول الملخص**.

فريق Node/joneps يستدعي API فقط ويحفظ النتائج في PostgreSQL — **بدون** إعادة حساب الدرجات.

---

## الهيكل التقييمي

```mermaid
flowchart LR
    Upload[Multipart + settings] --> Extract[OCR Extract]
    Extract --> Criteria[Criteria Matrix]
    Criteria --> LLM[LLM per company]
    LLM --> Scoring[scoring.py]
    Scoring --> Response[EvaluatorRun JSON]
    Response --> Node[Node saves to DB]
```

| طبقة | الملف | الوصف |
|------|-------|--------|
| OCR | [`qwen_bridge.py`](app/evaluator/qwen_bridge.py) + [`../ocr_pipeline.py`](../ocr_pipeline.py) | PDF/صور/docx/txt |
| معايير + LLM | [`criteria.py`](app/evaluator/criteria.py), [`engine.py`](app/evaluator/engine.py) | مصفوفة ثابتة + تقييم كل بند |
| درجات حتمية | [`scoring.py`](app/evaluator/scoring.py) | admin + financial + weighted + summary |

---

## المعادلات (مطبّقة في API)

### 1. الفرز الإداري

```
required_bond = tender_estimated_value × bond_percentage / 100
admin_pass = bid_bond_value >= required_bond AND has_proof_document
```

- `administrative_status`: `pass` | `fail` | `insufficient_data`
- عند `fail`: `administrative_excluded=true`, `status=administratively_excluded`, `weighted_overall_score=0`

### 2. الدرجة الفنية (Technical)

متوسط درجات `policy_evaluations` من Qwen (كما كان `overall_score`).

### 3. الدرجة المالية (Financial)

$$\text{financial\_score} = \frac{\min(\text{bids})}{\text{current\_bid}} \times 100$$

شركة واحدة فقط → `100`. بدون `financial_bid_value` → `null`.

### 4. الدرجة النهائية المووزنة

$$\text{weighted\_overall} = T \times w_{tech} + F \times w_{fin}$$

الأوزان تُ normaliz e تلقائياً إذا مجموعهما ≠ 1.

### 5. حقول الملخص (حتمية)

| حقل | المصدر |
|-----|--------|
| `risk_score` | بنود `not_met` / `insufficient_evidence` + OCR ضعيف + فشل إداري |
| `completeness_score` | تغطية المعايير × نسبة الملفات المستخرجة |
| `confidence_score` | نسبة `ocr_quality == good` |
| `strengths` | تجميع بنود `met` |
| `weaknesses` | تجميع `gaps_identified` |
| `risk_details` | ملاحظات إدارية + OCR + مالية |

---

## Endpoints

| Endpoint | الغرض |
|----------|--------|
| `GET /evaluator/status` | Qwen + `scoring_features` |
| `GET /evaluator/governance-template` | أمثلة JSON كاملة |
| `POST /evaluator/run` | بدء التقييم |
| `GET /evaluator/runs/{run_id}` | polling للنتائج |

**Base URL:** `http://127.0.0.1:8000`

---

## الطلب (Multipart)

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"شركة 1","bid_bond_value":6000,"financial_bid_value":95000,"has_bond_proof_document":true},{"company_number":2,"company_name":"شركة 2","bid_bond_value":5000,"financial_bid_value":100000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3,"require_bond_proof_document":true}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/الشروط.pdf" \
  -F "private_policies=@/path/to/المواصفات.pdf" \
  -F "company_1_files=@/path/to/عرض1.pdf" \
  -F "company_1_files=@/path/to/كفالة_دخول.pdf" \
  -F "company_2_files=@/path/to/عرض2.pdf"
```

### حقول multipart

| Field | مطلوب | الوصف |
|-------|--------|--------|
| `companies` | نعم* | JSON — `company_number`, `company_name`, `bid_bond_value`, `financial_bid_value`, `has_bond_proof_document` |
| `evaluation_settings` | لا | JSON — `bond_percentage`, `tender_estimated_value`, `tech_weight`, `fin_weight`, `require_bond_proof_document` |
| `public_policies` | لا | ملفات السياسات العامة |
| `private_policies` | لا | ملفات السياسات الخاصة |
| `company_{N}_files` | نعم | ملفات الشركة N |

\* يُستنتَر من `company_N_files` إذا حُذف `companies`.

### evaluation_settings (افتراضيات)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": null,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

---

## الاستجابة (Poll)

`GET /evaluator/runs/{run_id}` عند `status: "completed"`:

```json
{
  "id": "uuid",
  "status": "completed",
  "evaluation_settings": {
    "bond_percentage": 5.0,
    "tender_estimated_value": 100000,
    "tech_weight": 0.7,
    "fin_weight": 0.3
  },
  "scoring_notes": [],
  "criteria_matrix": [ { "criterion_id": "pub-001", "policy_title": "..." } ],
  "results": [
    {
      "company_id": 1,
      "company_name": "شركة 1",
      "technical_score": 72.5,
      "overall_score": 72.5,
      "financial_score": 100.0,
      "weighted_overall_score": 80.75,
      "administrative_status": "pass",
      "administrative_excluded": false,
      "status": "partially_compliant",
      "risk_score": 28,
      "completeness_score": 91,
      "confidence_score": 85,
      "strengths": "• ...",
      "weaknesses": "• ...",
      "risk_details": "...",
      "policy_evaluations": [
        {
          "criterion_id": "pub-001",
          "policy_title": "...",
          "policy_type": "public",
          "compliance_status": "met",
          "score": 100,
          "gaps_identified": "",
          "recommendations": ""
        }
      ]
    }
  ],
  "extraction_logs": [ { "ocr_quality": "good", "method": "pdf_ocr" } ]
}
```

**ملاحظة توافق:** `overall_score` = `technical_score` (alias للعملاء القدامى).

### قيم status

| status | المعنى |
|--------|--------|
| `compliant` | فني ≥ 80% |
| `partially_compliant` | فني 40–79% |
| `non_compliant` | فني < 40% |
| `administratively_excluded` | فشل فرز إداري — `weighted_overall_score = 0` |

---

## ربط جداول PostgreSQL (Node)

### جدول `evaluations`

| عمود DB | حقل API |
|---------|---------|
| `compliance_status` | `status` (انظر mapping أعلاه) |
| `score` / technical | `technical_score` أو `overall_score` |
| `financial_score` | `financial_score` |
| `overall_score` (نهائي) | `weighted_overall_score` |
| `risk_score` | `risk_score` |
| `completeness_score` | `completeness_score` |
| `confidence_score` | `confidence_score` |
| `strengths` | `strengths` |
| `weaknesses` | `weaknesses` |
| `risk_details` | `risk_details` |
| `administrative_status` | `administrative_status` |
| `administrative_excluded` | `administrative_excluded` |

### جدول `evaluation_matrix_items`

| عمود DB | حقل API |
|---------|---------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

---

## عميل Node.js (polling)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

async function runEvaluation({
  companies,
  evaluationSettings,
  publicPaths = [],
  privatePaths = [],
  companyFiles = {},
}) {
  const form = new FormData();
  form.append('companies', JSON.stringify(companies));
  form.append('evaluation_settings', JSON.stringify(evaluationSettings));
  form.append('output_language', 'match_document');

  for (const p of publicPaths) form.append('public_policies', fs.createReadStream(p));
  for (const p of privatePaths) form.append('private_policies', fs.createReadStream(p));
  for (const [num, paths] of Object.entries(companyFiles)) {
    for (const p of paths) form.append(`company_${num}_files`, fs.createReadStream(p));
  }

  const { run_id } = await (await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form })).json();

  for (;;) {
    const run = await (await fetch(`${BASE}/evaluator/runs/${run_id}`)).json();
    if (run.status === 'completed') return mapToDb(run);
    if (run.status === 'failed') throw new Error(run.error);
    await new Promise((r) => setTimeout(r, 3000));
  }
}

function mapToDb(run) {
  return run.results.map((c) => ({
    company_id: c.company_id,
    technical_score: c.technical_score,
    financial_score: c.financial_score,
    weighted_overall_score: c.weighted_overall_score,
    administrative_status: c.administrative_status,
    administrative_excluded: c.administrative_excluded,
    risk_score: c.risk_score,
    completeness_score: c.completeness_score,
    confidence_score: c.confidence_score,
    strengths: c.strengths,
    weaknesses: c.weaknesses,
    risk_details: c.risk_details,
    matrix_items: c.policy_evaluations,
    run_id: run.id,
  }));
}
```

---

## ما يبقى على Node فقط

- رفع FTP / UI
- حفظ `evaluations` + `evaluation_matrix_items` في DB
- عرض التقارير — **بدون** Gemini وبدون إعادة حساب الدرجات

---

## التشغيل

```bash
cd isolated-fastapi
source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

**Swagger:** http://127.0.0.1:8000/docs

---

## متغيرات البيئة

```env
LLM_PROVIDER=qwen
QWEN_PROJECT_ROOT=..
QWEN_ENABLED=true
EVALUATOR_PREWARM_QWEN=false
EVALUATOR_OCR_CACHE_ENABLED=true
```

---

## ملفات مرجعية

| الملف | الدور |
|-------|--------|
| [`app/evaluator/scoring.py`](app/evaluator/scoring.py) | admin + financial + summary |
| [`app/evaluator/models.py`](app/evaluator/models.py) | Pydantic schemas |
| [`app/evaluator/engine.py`](app/evaluator/engine.py) | pipeline |
| [`app/api/routes/evaluator.py`](app/api/routes/evaluator.py) | HTTP API |
| [`tests/test_scoring.py`](tests/test_scoring.py) | unit tests للمعادلات |
