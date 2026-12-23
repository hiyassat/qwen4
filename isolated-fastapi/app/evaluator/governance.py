"""Reference layout from parent project goverment_policy/ (Mode 8 governance)."""

from __future__ import annotations

from pathlib import Path

from app.config import settings


def governance_folder() -> Path:
    return (settings.qwen_project_root / "goverment_policy").resolve()


def governance_template() -> dict:
    folder = governance_folder()
    return {
        "governance_folder": str(folder),
        "folder_exists": folder.is_dir(),
        "shape": {
            "public_policies": ["file1.pdf", "file2.pdf", "..."],
            "private_policies": ["file1.pdf", "..."],
            "evaluation_settings": {
                "bond_percentage": 5.0,
                "tender_estimated_value": 100000,
                "tech_weight": 0.7,
                "fin_weight": 0.3,
                "require_bond_proof_document": True,
            },
            "companies": [
                {
                    "company_number": 1,
                    "company_name": "شركة التقنية",
                    "bid_bond_value": 5000,
                    "financial_bid_value": 95000,
                    "has_bond_proof_document": True,
                    "files": ["bid.pdf", "كفالة_دخول.pdf"],
                },
                {
                    "company_number": 2,
                    "company_name": "شركة الاستثمار",
                    "bid_bond_value": 5000,
                    "financial_bid_value": 100000,
                    "files": ["report.pdf"],
                },
            ],
        },
        "multipart_fields": {
            "companies": '[{"company_number":1,"company_name":"شركة التقنية","bid_bond_value":5000,"financial_bid_value":95000}]',
            "evaluation_settings": '{"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}',
            "public_policies": "Upload each public policy file (repeat field)",
            "private_policies": "Upload each private policy file (repeat field)",
            "company_1_files": "All files for company 1",
            "company_2_files": "All files for company 2",
        },
        "response_fields": {
            "per_company": [
                "technical_score",
                "overall_score",
                "financial_score",
                "weighted_overall_score",
                "administrative_status",
                "administrative_excluded",
                "risk_score",
                "completeness_score",
                "confidence_score",
                "strengths",
                "weaknesses",
                "risk_details",
                "policy_evaluations",
            ],
            "run_level": ["evaluation_settings", "scoring_notes"],
        },
        "example_companies_json": [
            {
                "company_number": 1,
                "company_name": "شركة التقنية الرقمية",
                "bid_bond_value": 5000,
                "financial_bid_value": 95000,
            },
            {
                "company_number": 2,
                "company_name": "شركة الاستثمار المالي",
                "bid_bond_value": 5000,
                "financial_bid_value": 100000,
            },
        ],
        "example_evaluation_settings": {
            "bond_percentage": 5.0,
            "tender_estimated_value": 100000,
            "tech_weight": 0.7,
            "fin_weight": 0.3,
            "require_bond_proof_document": True,
        },
        "local_files": sorted(p.name for p in folder.iterdir()) if folder.is_dir() else [],
    }
