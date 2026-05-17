"""
Multi-Agent Research System
============================
Breaks complex research questions into specialized sub-agents.
Each agent has a role, goal, and tools. They collaborate to produce
a comprehensive, cited research report — like having a full research team.

Architecture: CrewAI-inspired multi-agent orchestration.
Real-world use: Investment research, market analysis, academic research, due diligence.
"""

import os, json
from dataclasses import dataclass, field
from typing import Callable, Optional
from datetime import datetime
from openai import OpenAI
import requests

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
SERPER_KEY = os.getenv("SERPER_API_KEY")


# ── TOOLS AVAILABLE TO AGENTS ─────────────────────────────────────────────────

def web_search(query: str, num: int = 5) -> list[dict]:
    """Search the web for information."""
    r = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": SERPER_KEY, "Content-Type": "application/json"},
        json={"q": query, "num": num},
    )
    if r.ok:
        return [{"title": i.get("title",""), "snippet": i.get("snippet",""), "url": i.get("link","")}
                for i in r.json().get("organic", [])[:num]]
    return []

def news_search(query: str) -> list[dict]:
    """Search for recent news."""
    r = requests.post(
        "https://google.serper.dev/news",
        headers={"X-API-KEY": SERPER_KEY, "Content-Type": "application/json"},
        json={"q": query, "num": 5, "tbs": "qdr:m"},
    )
    if r.ok:
        return [{"title": i.get("title",""), "snippet": i.get("snippet",""), "date": i.get("date","")}
                for i in r.json().get("news", [])[:5]]
    return []

TOOL_REGISTRY = {
    "web_search": web_search,
    "news_search": news_search,
}


# ── AGENT DEFINITION ──────────────────────────────────────────────────────────

@dataclass
class Agent:
    name: str
    role: str
    goal: str
    backstory: str
    tools: list[str] = field(default_factory=list)
    output: Optional[str] = None
    sources: list[str] = field(default_factory=list)

    def run(self, task: str, context: str = "") -> str:
        """Execute the agent's task using available tools."""

        # Step 1: Plan tool calls
        plan_prompt = f"""
You are {self.name}, a {self.role}.
Your goal: {self.goal}

Task: {task}
Context from other agents: {context[:1000] if context else 'None yet'}
Available tools: {self.tools}

What searches/lookups do you need to complete this task?
Return JSON: {{"searches": ["query1", "query2", ...], "news_searches": ["query1", ...]}}
Keep it to 3-4 searches maximum.
"""
        plan_response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": plan_prompt}],
            response_format={"type": "json_object"},
            max_tokens=300,
        )
        plan = json.loads(plan_response.choices[0].message.content)

        # Step 2: Execute tool calls
        gathered_info = []
        for query in plan.get("searches", [])[:4]:
            if "web_search" in self.tools:
                results = web_search(query)
                for r in results[:3]:
                    gathered_info.append(f"[WEB] {r['title']}: {r['snippet']}")
                    self.sources.append(r.get("url", ""))

        for query in plan.get("news_searches", [])[:3]:
            if "news_search" in self.tools:
                results = news_search(query)
                for r in results[:2]:
                    gathered_info.append(f"[NEWS] {r['title']} ({r.get('date','')}): {r['snippet']}")

        info_text = "\n".join(gathered_info[:20])

        # Step 3: Synthesize findings
        synthesize_prompt = f"""
You are {self.name}, a {self.role}.
Backstory: {self.backstory}
Your goal: {self.goal}

Task: {task}
Context from other agents: {context[:800] if context else 'None'}

Information gathered:
{info_text}

Complete your task thoroughly. Be specific with data and facts. Cite sources where possible.
Write in a professional, analytical tone. 300-500 words.
"""
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": synthesize_prompt}],
            max_tokens=700,
        )
        self.output = response.choices[0].message.content
        return self.output


# ── CREW DEFINITION ───────────────────────────────────────────────────────────

class ResearchCrew:
    """
    Orchestrates multiple specialized agents to complete complex research.
    Agents share context and build on each other's work.
    """

    def __init__(self, topic: str):
        self.topic = topic
        self.agents = self._build_agents()
        self.shared_context = {}

    def _build_agents(self) -> list[Agent]:
        return [
            Agent(
                name="Dr. Morgan",
                role="Senior Research Analyst",
                goal="Gather comprehensive factual background on the topic",
                backstory="You have 15 years of experience in market research and always ground your findings in data.",
                tools=["web_search", "news_search"],
            ),
            Agent(
                name="Alex Chen",
                role="Financial Intelligence Specialist",
                goal="Analyze market size, economic data, investment trends, and financial implications",
                backstory="Former Goldman Sachs analyst who specializes in quantifying market opportunities.",
                tools=["web_search", "news_search"],
            ),
            Agent(
                name="Jamie Rivera",
                role="Competitive Landscape Expert",
                goal="Map the competitive landscape, key players, their positioning and strategies",
                backstory="Spent 10 years at McKinsey analyzing competitive dynamics across industries.",
                tools=["web_search"],
            ),
            Agent(
                name="Sam Park",
                role="Risk & Trend Analyst",
                goal="Identify risks, emerging trends, regulatory factors, and future scenarios",
                backstory="Former think-tank researcher specializing in risk assessment and future forecasting.",
                tools=["web_search", "news_search"],
            ),
            Agent(
                name="Chris Thompson",
                role="Strategic Advisor",
                goal="Synthesize all research into actionable strategic recommendations",
                backstory="CEO advisor who turns complex research into clear, prioritized action plans.",
                tools=[],  # This agent synthesizes — no tools needed
            ),
        ]

    def run(self) -> dict:
        """Execute agents sequentially, passing context forward."""
        print(f"\n🔬 RESEARCH CREW ACTIVATED")
        print(f"   Topic: {self.topic}")
        print(f"   Agents: {', '.join([a.name for a in self.agents])}\n")

        tasks = [
            f"Research the factual background of: {self.topic}. Cover definition, history, current state, and key statistics.",
            f"Analyze the financial and market aspects of: {self.topic}. Market size, growth rate, investment flows, economic impact.",
            f"Map the competitive landscape for: {self.topic}. Key players, market leaders, challengers, and their differentiators.",
            f"Identify risks, trends, and future scenarios for: {self.topic}. What could change? What are the regulatory and macro risks?",
            f"Based on all the research, provide strategic recommendations for someone evaluating opportunities in: {self.topic}.",
        ]

        accumulated_context = ""
        for agent, task in zip(self.agents, tasks):
            print(f"  🤖 {agent.name} ({agent.role}) working...")
            output = agent.run(task, accumulated_context)
            self.shared_context[agent.name] = output
            accumulated_context += f"\n\n=== {agent.name} ({agent.role}) ===\n{output}"
            print(f"     ✅ Complete ({len(output.split())} words)")

        return self.shared_context


# ── REPORT GENERATOR ──────────────────────────────────────────────────────────

def compile_final_report(topic: str, crew_output: dict, agents: list[Agent]) -> str:
    """Compiles all agent outputs into a formatted research report."""

    sections = "\n\n".join([
        f"## {role}\n{content}"
        for role, content in crew_output.items()
    ])

    all_sources = list(set([s for a in agents for s in a.sources if s]))[:10]
    sources_text = "\n".join([f"- {s}" for s in all_sources]) if all_sources else "- Sources gathered via real-time web search"

    report = f"""# RESEARCH REPORT: {topic.upper()}
Generated: {datetime.now().strftime("%B %d, %Y at %H:%M")}
Research Team: Multi-Agent AI System (5 Specialized Agents)

---

{sections}

---

## Sources & References
{sources_text}

---
*This report was generated by an autonomous multi-agent research system.
Each section was produced by a specialized AI agent with domain expertise.
Verify critical data points before making decisions.*
"""
    return report


# ── ORCHESTRATOR ──────────────────────────────────────────────────────────────

def run_research(topic: str, save_report: bool = True) -> str:
    """
    Entry point: provide a research question, get a comprehensive report.

    Examples:
    - "The AI Agent market opportunity in 2025"
    - "Electric vehicle adoption in emerging markets"
    - "SaaS pricing strategies for B2B companies"
    - "Impact of AI on the legal industry"
    """
    crew = ResearchCrew(topic)
    crew_output = crew.run()
    report = compile_final_report(topic, crew_output, crew.agents)

    if save_report:
        safe_name = topic[:40].replace(" ", "_").lower()
        filename = f"research_{safe_name}_{datetime.now().strftime('%Y%m%d')}.md"
        with open(filename, "w") as f:
            f.write(report)
        print(f"\n📄 Report saved to {filename}")

    print("\n" + "═" * 70)
    print(report[:1000] + "...\n[Full report saved to file]")
    return report


# ── DEMO ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Change this to any research question
    RESEARCH_TOPIC = "AI Agents market opportunity and key players in 2025"

    report = run_research(RESEARCH_TOPIC)
    print(f"\n✅ Research complete. Full report generated.")
