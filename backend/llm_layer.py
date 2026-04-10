from google import genai
from google.genai import types
import config

def get_market_commentary(ticker, risk_score, regime, adv_signal, top_features):
    if not hasattr(config, "GEMINI_API_KEY") or not config.GEMINI_API_KEY or config.GEMINI_API_KEY == "your-api-key-here":
        return "Please set GEMINI_API_KEY in backend/config.py to enable live Analyst commentary."
    
    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        
        ft_str = ", ".join(top_features) if top_features else "Pattern recognition algorithms"
        
        prompt = (f"Act as a quantitative hedge fund analyst. Provide a professional 2-sentence "
                  f"market commentary for {ticker}.\n"
                  f"Context: Master Risk Score is {risk_score:.0f}/100. Regime is {regime}. "
                  f"Top Risk Drivers (SHAP Explainer): {ft_str}. "
                  f"Core Advisory Signal: {adv_signal}.\n"
                  f"Keep it extremely concise, institutional, and insightful. No fluff.")
        
        response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=80,
                temperature=0.3,
            )
        )
        return response.text.strip()
    except Exception as e:
        err_str = str(e)
        if "429" in err_str:
            return "AI Analyst is cooling down (Rate Limit). Please wait a few seconds..."
        if "404" in err_str:
            return "Model not found. Verifying connection..."
        return f"Analyst Offline: {err_str[:50]}..."

