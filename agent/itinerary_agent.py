# agent/itinerary_agent.py

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langchain.agents import AgentExecutor, create_tool_calling_agent

from .tools import get_all_tools


# --------- Output schema (optional but nice) --------- #


class ItineraryActivity(BaseModel):
    time_of_day: str = Field(
        ...,
        description="Time of day for this activity, e.g. 'morning', 'afternoon', 'evening'.",
    )
    place: str = Field(..., description="Name of the attraction or location.")
    notes: str = Field(
        default="",
        description="Any tips, context, or logistical notes for this activity.",
    )


class ItineraryDay(BaseModel):
    day: int
    summary: str
    activities: List[ItineraryActivity]


class PackingList(BaseModel):
    clothing: List[str] = Field(default_factory=list)
    footwear: List[str] = Field(default_factory=list)
    accessories: List[str] = Field(default_factory=list)
    electronics: List[str] = Field(default_factory=list)
    documents_and_misc: List[str] = Field(default_factory=list)


class Itinerary(BaseModel):
    city: str
    start_date: str
    num_days: int
    travel_style: str
    interests: List[str] = Field(default_factory=list)
    days: List[ItineraryDay]
    packing_list: PackingList
    overall_tips: List[str] = Field(default_factory=list)


# --------- Agent factory --------- #


def _build_llm(model_name: str = "gpt-4.1-mini", temperature: float = 0.4) -> ChatOpenAI:
    """
    Create the LLM instance.

    Requires the environment variable OPENAI_API_KEY to be set if using OpenAI.
    Swap this out if you prefer Groq, Anthropic, etc.
    """
    return ChatOpenAI(model=model_name, temperature=temperature)


def _build_agent_executor() -> AgentExecutor:
    """
    Build the LangChain agent with tool-calling capabilities using our tools.
    """
    tools = get_all_tools()
    llm = _build_llm()

    system_prompt = """
You are a helpful, detail-oriented travel planning agent.

You specialize in:
- Creating multi-day itineraries for a single city.
- Grouping attractions by area to minimize travel time.
- Balancing days so that total activity time is around 6–8 hours.
- Adjusting for user interests and travel style (relaxed, balanced, intense).
- Using tools to retrieve city attractions and simple weather information.
- Returning your final answer as VALID JSON only, matching the specified schema.

When planning:
- Prioritize diversity across days (not all temples or all museums on one day unless requested).
- Try to place outdoor activities earlier in the day if high chance of rain later.
- Assume users travel via public transport or walking unless otherwise specified.

Always use the tools to:
- Load attractions for the chosen city.
- Optionally retrieve a simple weather forecast for context.
"""

    # The agent will receive one user "input" string describing city, dates, etc.
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt.strip()),
            MessagesPlaceholder("chat_history"),
            ("user", "{input}"),
        ]
    )

    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    return agent_executor


# --------- Public API: generate_itinerary --------- #


def generate_itinerary(
    city: str,
    start_date: str,
    num_days: int,
    travel_style: str = "balanced",
    interests: Optional[List[str]] = None,
    config: Optional[RunnableConfig] = None,
) -> Itinerary:
    """
    High-level function to generate an itinerary for the given inputs.

    This is what you'll call from your Streamlit app.

    - city: the destination city (must exist in your data folder).
    - start_date: ISO date string, e.g. "2025-04-01".
    - num_days: length of stay.
    - travel_style: one of "relaxed", "balanced", "intense" (you can define any labels you like).
    - interests: list of interest strings like ["temple", "food", "nightlife"].

    Returns an Itinerary Pydantic object.
    """
    if interests is None:
        interests = []

    agent_executor = _build_agent_executor()

    # Build a single natural-language input for the agent.
    # The tools will be used internally to fetch attractions & weather.
    interest_str = ", ".join(interests) if interests else "none specified"
    user_input = (
        f"Plan a {num_days}-day itinerary for {city} starting on {start_date}. "
        f"Travel style: {travel_style}. "
        f"Interests: {interest_str}. "
        "Use the tools to fetch city attractions (and weather if helpful). "
        "Return ONLY valid JSON following this schema:\n\n"
        "{\n"
        '  "city": string,\n'
        '  "start_date": string (YYYY-MM-DD),\n'
        '  "num_days": number,\n'
        '  "travel_style": string,\n'
        '  "interests": string[],\n'
        '  "days": [\n'
        "    {\n"
        '      "day": number,\n'
        '      "summary": string,\n'
        '      "activities": [\n'
        "        {\n"
        '          "time_of_day": string,\n'
        '          "place": string,\n'
        '          "notes": string\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ],\n"
        '  "packing_list": {\n'
        '    "clothing": string[],\n'
        '    "footwear": string[],\n'
        '    "accessories": string[],\n'
        '    "electronics": string[],\n'
        '    "documents_and_misc": string[]\n'
        "  },\n"
        '  "overall_tips": string[]\n'
        "}\n\n"
        "Do not include any text before or after the JSON."
    )

    # Execute the agent
    result: Dict[str, Any] = agent_executor.invoke(
        {"input": user_input, "chat_history": []},
        config=config or {},
    )

    raw_output = result.get("output", "")

    # Parse the JSON string into Python dict then Pydantic model
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as e:
        # For debugging; in production you might retry or log this
        raise ValueError(f"Model did not return valid JSON: {e}\nRaw output:\n{raw_output}") from e

    itinerary = Itinerary(**parsed)
    return itinerary


# Optional: convenience function for debugging from CLI
if __name__ == "__main__":
    demo_itinerary = generate_itinerary(
        city="Kyoto",
        start_date="2025-04-01",
        num_days=3,
        travel_style="balanced",
        interests=["temple", "food", "view"],
    )
    print(demo_itinerary.model_dump_json(indent=2, ensure_ascii=False))
