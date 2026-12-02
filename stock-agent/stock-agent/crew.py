"""CrewAI crew: 3 specialist analysts + 1 chief strategist who issues the recommendation."""
from __future__ import annotations

import os

from crewai import LLM, Agent, Crew, Process, Task

from tools import fundamental_data, market_news, technical_data

DEFAULT_MODEL = os.getenv("LLM_MODEL", "gemini/gemini-3.5-flash-lite")


def build_llm(model: str | None = None, api_key: str | None = None) -> LLM:
    """Any LiteLLM-style id works: 'gemini/gemini-3.5-flash-lite' (free tier), 'groq/llama-3.3-70b-versatile',
    'openai/gpt-4o-mini', 'anthropic/claude-sonnet-4-5' ... The matching *_API_KEY env var must be set,
    or pass api_key here."""
    kwargs = {"model": model or DEFAULT_MODEL, "temperature": 0.2, "max_tokens": 3000}
    if api_key:
        kwargs["api_key"] = api_key
    return LLM(**kwargs)


def build_crew(ticker: str, horizon: str, risk: str, llm: LLM) -> Crew:
    fundamental = Agent(
        role="Senior Fundamental Equity Analyst",
        goal=f"Assess the intrinsic quality and valuation of {ticker}",
        backstory="CFA charterholder with 15 years covering global equities. Focuses on valuation vs growth, "
                  "margins, returns on capital, balance-sheet strength and cash generation. Never invents numbers.",
        tools=[fundamental_data], llm=llm, max_iter=4, allow_delegation=False, verbose=False,
    )
    technical = Agent(
        role="Chief Technical Analyst",
        goal=f"Read the price action of {ticker} and define trend, momentum, levels and risk",
        backstory="CMT-certified chart analyst. Combines trend, momentum, volatility and volume signals "
                  "and always gives concrete support/resistance and stop levels.",
        tools=[technical_data], llm=llm, max_iter=4, allow_delegation=False, verbose=False,
    )
    news = Agent(
        role="Market News & Sentiment Analyst",
        goal=f"Identify the news catalysts, risks and overall sentiment around {ticker}",
        backstory="Former financial journalist turned sentiment analyst. Separates signal from noise, "
                  "flags earnings, regulatory, macro, management and sector events, and cites headlines.",
        tools=[market_news], llm=llm, max_iter=4, allow_delegation=False, verbose=False,
    )
    strategist = Agent(
        role="Chief Investment Strategist",
        goal=f"Combine all analyses into one clear, risk-aware recommendation on {ticker}",
        backstory="Portfolio manager who weighs fundamentals, technicals and news, is explicit about "
                  "conflicting signals and uncertainty, and always states what would change the view.",
        llm=llm, max_iter=3, allow_delegation=False, verbose=False,
    )

    t_fund = Task(
        description=(
            f"Use the Fundamental Data Tool ONCE with ticker '{ticker}'. Then write a fundamental analysis: "
            "(1) business snapshot, (2) valuation (cheap/fair/expensive vs growth & margins), (3) profitability & growth, "
            "(4) balance sheet & cash flow, (5) analyst consensus, (6) fundamental score out of 10 with 3 bullet reasons. "
            "Use only numbers returned by the tool; say 'n/a' when missing."
        ),
        expected_output="Concise markdown fundamental analysis with a score /10.",
        agent=fundamental,
    )
    t_tech = Task(
        description=(
            f"Use the Technical Indicator Tool ONCE with ticker '{ticker}'. Write a technical analysis for a {horizon} horizon: "
            "(1) trend, (2) momentum (RSI/MACD), (3) volatility & volume, (4) key support/resistance, "
            "(5) suggested entry zone, stop-loss and targets (use ATR/levels), (6) technical score out of 10 with bias "
            "(Bullish/Neutral/Bearish)."
        ),
        expected_output="Concise markdown technical analysis with levels and a score /10.",
        agent=technical,
    )
    t_news = Task(
        description=(
            f"Use the Market News Tool ONCE with ticker '{ticker}'. Write a news & sentiment analysis: "
            "(1) top 3-5 themes/catalysts with the headline that supports each, (2) key risks, "
            "(3) overall sentiment (Positive/Neutral/Negative) and a sentiment score out of 10. "
            "Do not fabricate news that is not in the tool output."
        ),
        expected_output="Concise markdown news & sentiment analysis with a score /10.",
        agent=news,
    )
    t_reco = Task(
        description=(
            f"Using the three analyses, produce the final investment report for {ticker}. "
            f"Investor profile: {horizon} horizon, {risk} risk tolerance. Structure exactly:\n"
            "## Recommendation: STRONG BUY / BUY / HOLD / SELL / STRONG SELL (pick one) with confidence (Low/Medium/High)\n"
            "### Summary (3 sentences)\n"
            "### Scorecard (table: Fundamental, Technical, News, Overall - score /10 and one-line reason)\n"
            "### Bull case / Bear case (3 bullets each)\n"
            "### Trade plan (entry zone, stop-loss, target 1, target 2, suggested position sizing for the risk profile)\n"
            "### Conflicting signals & what would change this view\n"
            "End with: '*Educational analysis only - not financial advice.*'"
        ),
        expected_output="Final markdown investment report following the exact structure.",
        agent=strategist,
        context=[t_fund, t_tech, t_news],
    )

    return Crew(
        agents=[fundamental, technical, news, strategist],
        tasks=[t_fund, t_tech, t_news, t_reco],
        process=Process.sequential,
        max_rpm=int(os.getenv("MAX_RPM", "8")),  # stay inside free-tier rate limits
        verbose=False,
    )


def run_analysis(ticker: str, horizon: str = "medium-term (3-6 months)", risk: str = "moderate",
                 model: str | None = None, api_key: str | None = None) -> dict:
    """Returns {'final': str, 'fundamental': str, 'technical': str, 'news': str}."""
    llm = build_llm(model, api_key)
    crew = build_crew(ticker.strip().upper(), horizon, risk, llm)
    result = crew.kickoff()
    outs = [t.output.raw if t.output else "" for t in crew.tasks]
    return {"final": result.raw, "fundamental": outs[0], "technical": outs[1], "news": outs[2]}


if __name__ == "__main__":  # quick CLI test:  python crew.py AAPL
    import sys
    print(run_analysis(sys.argv[1] if len(sys.argv) > 1 else "AAPL")["final"])
