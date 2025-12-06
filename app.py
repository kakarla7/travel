import streamlit as st
from datetime import date, timedelta

from agent.itinerary_agent import generate_itinerary, Itinerary

# ----------------- Page config ----------------- #

st.set_page_config(
    page_title="Travel Navigator Agent",
    page_icon="🌏",
    layout="wide",
)

st.title("🌏 Travel Navigator Agent")
st.write(
    "Generate a smart, multi-day itinerary with an LLM-powered agent that uses tools "
    "for city attractions and (optionally) weather."
)

st.markdown("---")

# ----------------- Sidebar inputs ----------------- #

st.sidebar.header("Trip Details")

# You can later swap this to a selectbox once you have multiple cities configured
city = st.sidebar.text_input(
    "City",
    value="Kyoto",
    help="Must match a city you have attractions data for (e.g., Kyoto).",
)

today = date.today()
start_date = st.sidebar.date_input(
    "Start date",
    value=today + timedelta(days=7),
)

num_days = st.sidebar.slider(
    "Number of days",
    min_value=1,
    max_value=10,
    value=3,
)

travel_style = st.sidebar.selectbox(
    "Travel style",
    options=["relaxed", "balanced", "intense"],
    index=1,
    help="Relaxed = fewer activities per day, intense = packed days.",
)

interests_raw = st.sidebar.text_input(
    "Interests (comma-separated)",
    value="temple, food, views",
    help="Examples: museums, food, nightlife, hikes, temples, beaches",
)

st.sidebar.markdown("---")
run_button = st.sidebar.button("✨ Generate Itinerary")


# ----------------- Helper to render itinerary ----------------- #


def render_itinerary(itinerary: Itinerary):
    st.subheader(f"📍 {itinerary.city} — {itinerary.num_days} days")

    st.caption(
        f"Travel style: **{itinerary.travel_style}** | "
        f"Start date: **{itinerary.start_date}**"
    )

    # Days
    for day in itinerary.days:
        with st.expander(f"🗓️ Day {day.day}: {day.summary}", expanded=True if day.day == 1 else False):
            for activity in day.activities:
                st.markdown(
                    f"**{activity.time_of_day.title()}** — **{activity.place}**  \n"
                    f"{activity.notes}"
                )

    # Packing list
    st.markdown("---")
    st.subheader("🎒 Packing List")

    cols = st.columns(5)
    categories = [
        ("Clothing", itinerary.packing_list.clothing),
        ("Footwear", itinerary.packing_list.footwear),
        ("Accessories", itinerary.packing_list.accessories),
        ("Electronics", itinerary.packing_list.electronics),
        ("Documents & Misc", itinerary.packing_list.documents_and_misc),
    ]

    for col, (title, items) in zip(cols, categories):
        with col:
            st.markdown(f"**{title}**")
            if items:
                st.write("\n".join(f"- {item}" for item in items))
            else:
                st.write("_None specified_")

    # Overall tips
    if itinerary.overall_tips:
        st.markdown("---")
        st.subheader("💡 Overall Tips")
        st.write("\n".join(f"- {tip}" for tip in itinerary.overall_tips))

    # Raw JSON (for devs / recruiters)
    with st.expander("🔍 Raw JSON output (for developers / recruiters)"):
        st.json(itinerary.model_dump())


# ----------------- Main action ----------------- #

if run_button:
    if not city:
        st.error("Please enter a city.")
    else:
        interests = [
            x.strip()
            for x in interests_raw.split(",")
            if x.strip()
        ]

        st.info("This may take a few moments while the agent plans your trip...")
        with st.spinner("Asking the travel agent LLM to plan your itinerary..."):
            try:
                itinerary = generate_itinerary(
                    city=city,
                    start_date=start_date.isoformat(),
                    num_days=num_days,
                    travel_style=travel_style,
                    interests=interests,
                )
            except Exception as e:
                st.error(
                    "Something went wrong while generating the itinerary. "
                    "Check the logs / terminal for details."
                )
                st.exception(e)
            else:
                render_itinerary(itinerary)
else:
    st.markdown(
        "> 👈 Fill in your trip details on the left and click **“✨ Generate Itinerary”** "
        "to see the agent in action."
    )
