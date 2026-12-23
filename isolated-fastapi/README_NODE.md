# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do
# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });
# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |
| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |
| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |
| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types
# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |
| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |
| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |
| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types
# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |
| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |# Node.js Integration Guide — isolated-fastapi Evaluator

Connect your **joneps** / Node backend to the real AI evaluator (Qwen OCR + LLM + scoring).  
**You do not re-implement scoring in Node** — call the API and persist the JSON to PostgreSQL.

**Arabic full guide:** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md)

---

## Quick start

```env
# .env (Node)
EVALUATOR_API_URL=http://127.0.0.1:8000
```

```bash
# Start evaluator (GPU machine)
cd isolated-fastapi && source ../.venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/evaluator/status
curl http://127.0.0.1:8000/evaluator/governance-template
```

---

## Flow

```
Node uploads files (multipart)
    → POST /evaluator/run  →  { run_id }
    → GET  /evaluator/runs/{run_id}  (poll every 3s)
    → status === "completed"
    → map results → INSERT evaluations + evaluation_matrix_items
```

Large PDFs may take **minutes**. Always poll asynchronously.

---

## POST /evaluator/run (multipart)

| Field | Required | Description |
|-------|----------|-------------|
| `companies` | yes* | JSON array (see below) |
| `evaluation_settings` | no | JSON — bond %, weights, tender value |
| `output_language` | no | `match_document` \| `ar` \| `en` |
| `public_policies` | no | Repeat field per file |
| `private_policies` | no | Repeat field per file |
| `company_{N}_files` | yes | All files for company N |

\* Omit `companies` only if you upload `company_1_files`, `company_2_files`, … (auto-named companies).

### companies JSON

```json
[
  {
    "company_number": 1,
    "company_name": "شركة التقنية",
    "bid_bond_value": 6000,
    "financial_bid_value": 95000,
    "has_bond_proof_document": true
  },
  {
    "company_number": 2,
    "company_name": "شركة الاستثمار",
    "bid_bond_value": 5000,
    "financial_bid_value": 100000
  }
]
```

### evaluation_settings JSON (defaults shown)

```json
{
  "bond_percentage": 5.0,
  "tender_estimated_value": 100000,
  "tech_weight": 0.7,
  "fin_weight": 0.3,
  "require_bond_proof_document": true
}
```

### curl example

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"Co 1","bid_bond_value":6000,"financial_bid_value":95000}]' \
  -F 'evaluation_settings={"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}' \
  -F 'output_language=match_document' \
  -F "public_policies=@/path/to/policy.pdf" \
  -F "company_1_files=@/path/to/bid.pdf" \
  -F "company_1_files=@/path/to/كفالة.pdf"
```

---

## Poll response — map to DB

When `GET /evaluator/runs/{run_id}` returns `"status": "completed"`:

### Table `evaluations` (one row per company per run)

| PostgreSQL column | API field |
|-------------------|-----------|
| `compliance_status` | `results[].status` |
| `technical_score` | `results[].technical_score` |
| `financial_score` | `results[].financial_score` |
| `overall_score` (final weighted) | `results[].weighted_overall_score` |
| `risk_score` | `results[].risk_score` |
| `completeness_score` | `results[].completeness_score` |
| `confidence_score` | `results[].confidence_score` |
| `strengths` | `results[].strengths` |
| `weaknesses` | `results[].weaknesses` |
| `risk_details` | `results[].risk_details` |
| `administrative_status` | `results[].administrative_status` |
| `administrative_excluded` | `results[].administrative_excluded` |

**Legacy alias:** `overall_score` on each result = `technical_score` (same number).

### Table `evaluation_matrix_items` (one row per criterion per company)

| PostgreSQL column | API field |
|-------------------|-----------|
| `criterion_id` | `policy_evaluations[].criterion_id` |
| `compliance_status` | `policy_evaluations[].compliance_status` |
| `score` | `policy_evaluations[].score` |
| `gaps_identified` | `policy_evaluations[].gaps_identified` |
| `recommendations` | `policy_evaluations[].recommendations` |

### status values

| API `status` | Meaning |
|--------------|---------|
| `compliant` | Technical ≥ 80% |
| `partially_compliant` | Technical 40–79% |
| `non_compliant` | Technical < 40% |
| `administratively_excluded` | Admin fail — `weighted_overall_score = 0` |

---

## Node.js client (copy into joneps)

```javascript
import FormData from 'form-data';
import fs from 'fs';
import fetch from 'node-fetch';

const BASE = process.env.EVALUATOR_API_URL || 'http://127.0.0.1:8000';

/**
 * @param {object} opts
 * @param {Array} opts.companies - company_number, company_name, bid_bond_value, financial_bid_value
 * @param {object} opts.evaluationSettings - bond_percentage, tender_estimated_value, tech_weight, fin_weight
 * @param {string[]} opts.publicPaths
 * @param {string[]} opts.privatePaths
 * @param {Record<string, string[]>} opts.companyFiles - { "1": ["/path/a.pdf"], "2": [...] }
 */
async function runEvaluation(opts) {
  const form = new FormData();
  form.append('companies', JSON.stringify(opts.companies));
  form.append('evaluation_settings', JSON.stringify(opts.evaluationSettings || {}));
  form.append('output_language', 'match_document');

  for (const p of opts.publicPaths || []) {
    form.append('public_policies', fs.createReadStream(p));
  }
  for (const p of opts.privatePaths || []) {
    form.append('private_policies', fs.createReadStream(p));
  }
  for (const [num, paths] of Object.entries(opts.companyFiles || {})) {
    for (const p of paths) {
      form.append(`company_${num}_files`, fs.createReadStream(p));
    }
  }

  const startRes = await fetch(`${BASE}/evaluator/run`, { method: 'POST', body: form });
  if (!startRes.ok) {
    throw new Error(`Evaluator start failed: ${startRes.status} ${await startRes.text()}`);
  }
  const { run_id } = await startRes.json();

  for (;;) {
    const pollRes = await fetch(`${BASE}/evaluator/runs/${run_id}`);
    const run = await pollRes.json();
    if (run.status === 'completed') return run;
    if (run.status === 'failed') {
      throw new Error(run.error || run.progress?.message || 'Evaluator failed');
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}

/** Map API run → rows for your ORM / raw SQL */
function mapRunToDb(run) {
  return run.results.map((c) => ({
    evaluator_run_id: run.id,
    company_id: c.company_id,
    company_name: c.company_name,
    compliance_status: c.status,
    technical_score: c.technical_score ?? c.overall_score,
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
    matrix_items: c.policy_evaluations.map((pe) => ({
      criterion_id: pe.criterion_id,
      policy_title: pe.policy_title,
      policy_type: pe.policy_type,
      compliance_status: pe.compliance_status,
      score: pe.score,
      gaps_identified: pe.gaps_identified,
      recommendations: pe.recommendations,
    })),
  }));
}

module.exports = { runEvaluation, mapRunToDb };
```

### Example usage in Express route

```javascript
const path = require('path');
const { runEvaluation, mapRunToDb } = require('./evaluatorClient');

app.post('/api/tenders/:id/evaluate', async (req, res) => {
  const tender = await getTender(req.params.id);
  const bidders = await getBidders(req.params.id);

  const run = await runEvaluation({
    companies: bidders.map((b) => ({
      company_number: b.id,
      company_name: b.name,
      bid_bond_value: b.bid_bond_value,
      financial_bid_value: b.financial_bid_value,
      has_bond_proof_document: b.has_bond_doc,
    })),
    evaluationSettings: {
      bond_percentage: tender.bond_percentage ?? 5,
      tender_estimated_value: tender.estimated_value,
      tech_weight: tender.tech_weight ?? 0.7,
      fin_weight: tender.fin_weight ?? 0.3,
    },
    publicPaths: tender.publicPolicyPaths,
    privatePaths: tender.privatePolicyPaths,
    companyFiles: Object.fromEntries(
      bidders.map((b) => [String(b.id), b.uploadedFilePaths])
    ),
  });

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |
| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |
| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`

| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`

| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |
| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`

| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`

| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |
| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`

| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`

  const rows = mapRunToDb(run);
  await saveEvaluations(req.params.id, rows);
  res.json({ run_id: run.id, companies: rows.length });
});
```

---

## What Node must NOT do

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |
| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |
| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`

| Do in isolated-fastapi | Do NOT duplicate in Node |
|------------------------|---------------------------|
| OCR / PDF text extraction | ~~pdf-parse / Gemini for scoring~~ |
| Criteria matrix + LLM compliance | ~~evaluations.js mock scores~~ |
| Admin bond check | ~~recompute bond in JS~~ |
| Financial relative score | ~~lowest-bid formula in JS~~ |
| risk_score, strengths, … | ~~derive manually~~ |

Node keeps: **FTP/UI, auth, DB writes, reporting UI**.

---

## Supported file types

`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.docx`, `.txt`, `.md`

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Connection refused | Evaluator running on GPU host port 8000 |
| Run stays `extracting` | Large PDF — keep polling |
| `administratively_excluded` | `bid_bond_value` < required or missing bond doc |
| `financial_score: null` | Missing `financial_bid_value` on company |
| Qwen unavailable | `GET /evaluator/status` → `qwen_available: false` |

---

## API reference

- Swagger: http://127.0.0.1:8000/docs
- Template shapes: `GET /evaluator/governance-template`
- Scoring flags: `GET /evaluator/status` → `scoring_features`
