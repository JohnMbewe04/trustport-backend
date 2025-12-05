import os
import io
import json
import re

import numpy as np
import pdfplumber
import PIL.Image
import google.generativeai as genai
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

# --- CONFIGURATION ---
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

if not OPENAI_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set")
if not GEMINI_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set")


# --- APP SETUP ---
app = FastAPI(title="TrustPort Ultimate Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# PRIVACY GUARD
# ---------------------------------------------------------------------------
class PIISanitizer:
    def sanitize(self, text: str) -> str:
        text = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', '[EMAIL_REDACTED]', text)
        text = re.sub(r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', '[PHONE_REDACTED]', text)
        text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[SSN_REDACTED]', text)
        text = re.sub(r'\b\d{10,16}\b', '[ACCOUNT_REDACTED]', text)
        return text

# ---------------------------------------------------------------------------
# ENSEMBLE ENGINE
# ---------------------------------------------------------------------------
class EnsembleAnalyzer:
    def __init__(self):
        self.openai_client = OpenAI(api_key=OPENAI_KEY)
        genai.configure(api_key=GEMINI_KEY)
        try:
            self.gemini_model = genai.GenerativeModel("gemini-2.0-flash")
        except Exception:
            self.gemini_model = genai.GenerativeModel("gemini-pro")

    def analyze_initial(self, text: str) -> dict:
        """
        Origin, income, risk + AI-generated cash-flow and parsed transactions.
        Uses Basel III / IFRS 9-style credit thinking and FATF-style risk flags conceptually.
        """
        try:
            print("...Running Initial Analysis (Origin, Risk & Transactions)...")
            prompt = f"""
You are a senior cross-border banking underwriter and compliance analyst.

You are analysing a personal bank statement. When you think about risk, you use:

- Basel III–style credit risk ideas (probability of default for retail exposure,
  capital adequacy, liquidity),
- IFRS 9–style staging and expected credit loss (low / increased credit risk),
- FATF-style AML/CTF red-flag indicators (e.g. gambling, high-risk crypto,
  high-velocity or unusual transaction patterns, payments to high-risk merchants).

Important constraints:
- DO NOT fabricate or quote specific article/paragraph numbers from Basel III, IFRS 9, FATF, or any law.
- You are providing an AI-based analytical summary, not formal legal or regulatory advice.

From this bank statement text (may be truncated):

\"\"\"{text[:4000]}\"\"\"


Do ALL of the following:

1. Detect the most likely ORIGIN COUNTRY of this bank statement.
2. Detect the CURRENCY SYMBOL (e.g. $, £, €, ₹, ZMW).
3. Estimate MONTHLY INCOME (average of regular salary/credit entries).
4. Estimate SAVINGS RATE as a fraction 0–1.
5. Count RISK FLAGS as an integer number of concerning patterns 
   (gambling, high-risk crypto, payday loans, frequent cash advances, etc.)
   in a FATF-style sense.
6. Compute an overall CREDIT SCORE on a 300–850 scale for the origin country
   reflecting the customer's probability of default in a Basel III / IFRS 9–inspired way.
7. Assign a RISK PROFILE: "Low", "Medium" or "High".
8. Construct a CASH-FLOW HISTORY of 12 numeric values representing 
   end-of-month account balance for the last 12 months. It must show realistic
   ups and downs based on the pattern of income and spending in the statement.
9. Construct a PREDICTIVE CASH-FLOW sequence of 3 numeric values for the next 
   3 months, continuing the trend.
10. Extract up to 30 REPRESENTATIVE TRANSACTIONS from the statement
    (or your best reconstruction if dates are ambiguous). Prefer larger and
    recurring transactions (salary, rent, loan payments, gambling, etc.).

Each transaction must have:
- `date`: YYYY-MM-DD (best guess)
- `description`: short text
- `amount`: positive numeric amount (absolute value)
- `is_income`: true if it's a credit / money coming IN, false if debit / OUT
- `tag`: one label from this set:
   ["Verified Income","Recurring","Essential","Transport",
    "Risk Flag","Discretionary","Other"]
- `is_risky`: true if this transaction contributes to risk_flags (e.g. gambling,
   speculative crypto, payday loans), otherwise false.

Return ONLY valid JSON using this exact structure:

{{
  "origin_country": "<string>",
  "currency_symbol": "<string>",
  "monthly_income": <float>,
  "savings_rate": <float>,
  "risk_flags": <int>,
  "creditScore": <int>,
  "riskProfile": "<string>",
  "cashFlow": [<float>, <float>, ..., <float>],
  "predictiveFlow": [<float>, <float>, <float>],
  "transactions": [
    {{
      "date": "2024-03-01",
      "description": "Salary Deposit",
      "amount": 1200.00,
      "is_income": true,
      "tag": "Verified Income",
      "is_risky": false
    }}
  ]
}}
"""
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"GPT Error: {e}")
            # Conservative fallback
            return {
                "origin_country": "Unknown",
                "currency_symbol": "$",
                "monthly_income": 3000.0,
                "savings_rate": 0.1,
                "risk_flags": 0,
                "creditScore": 650,
                "riskProfile": "Medium",
                "cashFlow": [],
                "predictiveFlow": [],
                "transactions": [],
            }


    def convert_context(self, current_data: dict, target_country: str) -> dict:
        """
        Map origin score/income to target country & return reasoning.
        Uses Basel III / IFRS 9-style credit thinking and FATF-style AML concepts.
        """
        try:
            print(f"...Converting to {target_country} standards...")
            prompt = f"""
You are a senior credit underwriter and risk officer working in {target_country}.

You are assessing a customer whose original credit profile was computed from a foreign
bank statement. When reasoning about risk, you conceptually rely on:

- Basel III–style credit risk ideas (probability of default, capital adequacy,
  risk-weighted assets for retail exposure),
- IFRS 9–style expected credit loss and staging (low vs increased credit risk),
- FATF-style AML/CTF red-flag indicators (e.g. gambling, high-risk merchants,
  unusual transaction velocity or patterns).

Important constraints:
- Do NOT fabricate or quote specific article/paragraph numbers from Basel III, IFRS 9 or FATF.
- You are providing an AI-based analytical mapping, not legal or regulatory advice.

Foreign profile:

- Origin country: {current_data.get('origin_country', 'Unknown')}
- Origin currency symbol: {current_data.get('currency_symbol', '$')}
- Monthly income in origin currency: {current_data.get('monthly_income')}
- Savings rate (0–1 fraction): {current_data.get('savings_rate')}
- Risk flags (count): {current_data.get('risk_flags')}
- Home-country score (300–850 scale): {current_data.get('creditScore')}

Your tasks:

1. Convert the monthly income into the *local* currency for {target_country}
   using a reasonable approximate FX rate. Round to a whole number.
2. Map the 300–850 home-country score to the usual local consumer scoring range
   used in {target_country} (for example, UK 0–999, Germany 0–100, etc.).
3. Adjust the local score in a way that:
   - rewards stronger savings_rate,
   - penalizes higher risk_flags,
   - keeps the result realistic for typical borrowers in {target_country}.
4. Write a short one-line analysis_note summarizing overall credit risk in
   Basel III / IFRS 9 style language (e.g. "low probability of default retail exposure",
   "moderate risk borrower", etc.) without citing clause numbers.
5. Write a slightly longer score_explanation (2–4 sentences) of why the local score
   makes sense in the destination context, referencing these concepts at a high level.
6. Provide 2–6 short bullet-style risk_factors strings mentioning any
   Basel III / IFRS 9 / FATF-inspired considerations, but in plain English.

Return ONLY JSON with:

{{
  "converted_income": <int>,
  "target_currency_symbol": "<string>",
  "local_credit_score": <int>,
  "max_score_in_country": <int>,
  "analysis_note": "<short one-line summary>",
  "score_explanation": "<2-4 sentences explaining the score>",
  "risk_factors": ["<short bullet 1>", "<short bullet 2>", "..."]
}}
"""
            response = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"Conversion Error: {e}")
            base_income = float(current_data.get("monthly_income", 0) or 0)
            base_score = int(current_data.get("creditScore", 650) or 650)
            return {
                "converted_income": int(base_income),
                "target_currency_symbol": "$",
                "local_credit_score": base_score,
                "max_score_in_country": 850,
                "analysis_note": "Fallback: origin score mapped directly.",
                "score_explanation": (
                    "The origin-country score was used directly because the "
                    "conversion model was unavailable. No additional risk "
                    "adjustments were applied."
                ),
                "risk_factors": [
                    "Fallback mode: limited information available for local system."
                ],
            }

# ---------------------------------------------------------------------------
# HELPERS: VISION & PDF
# ---------------------------------------------------------------------------
def extract_text_and_fraud(file_bytes: bytes):
    """Reads text AND checks for apparent tampering using Gemini Vision."""
    try:
        image = PIL.Image.open(io.BytesIO(file_bytes))
        genai.configure(api_key=GEMINI_KEY)
        model = genai.GenerativeModel("gemini-2.0-flash")
        prompt = """
1. Transcribe all visible text from this financial document.
2. FRAUD CHECK: Look for obvious tampering (font inconsistencies, pixelation).
Return JSON:
{ "text": "<string>", "fraud_score": <int 0-100> }
"""
        config = genai.types.GenerationConfig(response_mime_type="application/json")
        response = model.generate_content([prompt, image], generation_config=config)
        data = json.loads(response.text)
        return data.get("text", ""), data.get("fraud_score", 0)
    except Exception:
        return "", 0


def extract_pdf(file_bytes: bytes) -> str:
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        return "".join([p.extract_text() or "" for p in pdf.pages])

# ---------------------------------------------------------------------------
# DATA MODELS
# ---------------------------------------------------------------------------
class ConversionRequest(BaseModel):
    origin_country: str
    currency_symbol: str
    monthly_income: float
    savings_rate: float
    risk_flags: int
    creditScore: int
    target_country: str


class LetterRequest(BaseModel):
    name: str
    score: int
    country: str

# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------
@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        filename = (file.filename or "").lower()

        # 1. Extraction & Fraud Check
        if filename.endswith(".pdf"):
            raw_text = extract_pdf(contents)
            fraud_score = 0
        else:
            raw_text, fraud_score = extract_text_and_fraud(contents)

        # 2. Sanitize PII
        sanitizer = PIISanitizer()
        safe_text = sanitizer.sanitize(raw_text)

        # 3. Initial AI Analysis
        analyzer = EnsembleAnalyzer()
        ai_data = analyzer.analyze_initial(safe_text)

        # 4. Normalize core fields
        origin_country = ai_data.get("origin_country", "Unknown")
        currency_symbol = ai_data.get("currency_symbol", "$")
        monthly_income = float(ai_data.get("monthly_income", 3000) or 3000)
        savings_rate = float(ai_data.get("savings_rate", 0.1) or 0.1)
        risk_flags = int(ai_data.get("risk_flags", 0) or 0)
        credit_score = int(
            ai_data.get("creditScore", ai_data.get("credit_score", 650)) or 650
        )
        risk_profile = ai_data.get("riskProfile", "Medium")

        core = {
            "origin_country": origin_country,
            "currency_symbol": currency_symbol,
            "monthly_income": monthly_income,
            "savings_rate": savings_rate,
            "risk_flags": risk_flags,
            "creditScore": credit_score,
            "riskProfile": risk_profile,
        }

        # 5. Cash-flow data
        cash_flow = ai_data.get("cashFlow") or []
        predictive_flow = ai_data.get("predictiveFlow") or []

        try:
            cash_flow = [float(x) for x in cash_flow]
        except Exception:
            cash_flow = []
        try:
            predictive_flow = [float(x) for x in predictive_flow]
        except Exception:
            predictive_flow = []

        if not cash_flow:
            # Fallback synthetic history based on income/savings
            cash_flow = []
            bal = 1000
            for _ in range(12):
                bal += (monthly_income * savings_rate) + np.random.randint(-300, 300)
                cash_flow.append(float(max(bal, 0)))

        if not predictive_flow:
            predictive_flow = []
            bal = cash_flow[-1] if cash_flow else 1000
            for _ in range(3):
                bal += monthly_income * savings_rate
                predictive_flow.append(float(max(bal, 0)))

        # 6. Transactions (just pass AI output through)
        txs = ai_data.get("transactions") or []
        # ensure it's at least a list
        if not isinstance(txs, list):
            txs = []

        return {
            **core,
            "fraudScore": int(fraud_score),
            "cashFlow": cash_flow,
            "predictiveFlow": predictive_flow,
            "transactions": txs,
        }
    except Exception as e:
        return {"error": True, "message": str(e)}


@app.post("/api/convert")
def convert_score(req: ConversionRequest):
    analyzer = EnsembleAnalyzer()
    current = req.dict()
    target_country = current.pop("target_country")
    return analyzer.convert_context(current, target_country)


@app.post("/api/generate-letter")
def generate_letter(req: LetterRequest):
    client = OpenAI(api_key=OPENAI_KEY)
    response = client.chat.completions.create(
        model="gpt-4o",  # you can switch back to gpt-4o-mini if you want cheaper letters
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert in international banking, credit risk, and "
                    "financial law. You draft formal financial / tenant verification "
                    "letters for banks, landlords, and immigration authorities.\n\n"
                    "When you describe risk, think in terms of Basel III-style credit "
                    "risk concepts (probability of default, retail exposure risk), "
                    "IFRS 9-style expected credit loss staging, and FATF-style AML/CTF "
                    "red-flag screening.\n\n"
                    "However, you must NOT fabricate or quote specific article or "
                    "paragraph numbers from any regulation. Speak at a high level in "
                    "plain English.\n\n"
                    "You are writing an AI-generated analytical summary based on the "
                    "supplied data and public regulatory concepts, not formal legal or "
                    "regulatory advice."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Write a formal verification letter for {req.name}, who is "
                    f"relocating to {req.country}. The internal AI-derived trust / "
                    f"credit score in the destination system is {req.score} "
                    f"on that system's scale.\n\n"
                    "The letter will be used to support applications with banks, "
                    "landlords, or immigration authorities.\n\n"
                    "Requirements:\n"
                    "- Use a professional, neutral tone.\n"
                    "- Begin with a formal salutation (e.g., 'To Whom It May Concern').\n"
                    "- Clearly summarise income stability, savings behaviour, and "
                    "overall credit risk as 'low', 'moderate', or 'elevated'.\n"
                    "- Briefly mention that the risk assessment is informed by "
                    "Basel III- and IFRS 9-style credit risk concepts, and that the "
                    "profile shows no significant FATF-style AML/CTF red flags "
                    "(unless you judge that a generic caution is appropriate).\n"
                    "- Explain in 1–2 short paragraphs why a party in "
                    f"{req.country} might reasonably view this applicant as "
                    "a reliable or manageable credit risk given the score.\n"
                    "- End with a short disclaimer paragraph explaining that this "
                    "letter is generated by an AI system based on the supplied "
                    "banking data and public regulatory concepts, and that it does "
                    "not constitute legal, financial, or regulatory advice.\n"
                ),
            },
        ],
    )
    return {"letter": response.choices[0].message.content}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
