"""Monitoring agent (LangChain create_agent + local Qwen with Ollama).

Reads plot-status from Kafka. When the state of a plot changes (ok → dry, ok → sensor_fault…),
the agent explains the situation to the farmer and recommends ONE action.
Reports are printed and sent to the Kafka topic agent-reports.
The agent never opens a valve: the farmer decides.

Run:  python agent_monitor.py
"""
import json, os
from typing import Literal
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import tool
from semantic import plot_info, classify, FORECAST

MODEL = os.environ.get("LLM_MODEL", "qwen2.5:3b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://ollama:11434")
BOOTSTRAP = os.environ.get("BOOTSTRAP", "kafka:9092")


# ---------------------------------------------------------------- tools of the agent
@tool
def get_plot_info(plot_id: str) -> str:
    """Return what we know about a plot: olive variety, area in hectares,
    normal moisture range (moisture_min, moisture_max in %) and its irrigation valve."""
    return json.dumps(plot_info(plot_id))


@tool
def get_rain_forecast(plot_id: str) -> str:
    """Return the rain expected on a plot in the next 24 hours, in mm."""
    return json.dumps(FORECAST.get(plot_id, {"rain_next_24h_mm": 0}))


# ---------------------------------------------------------------- answer format
class PlotReport(BaseModel):
    plot_id: str = Field(description="the plot, e.g. P3")
    level: Literal["info", "warning", "alert"] = Field(description="alert for dry or sensor_fault, info for ok")
    message: str = Field(description="1 or 2 simple sentences for the farmer, with the numbers")
    recommendation: str = Field(description="one action for the farmer, e.g. irrigate P3, check sensor S18, no action")


SYSTEM_PROMPT = (
    "You are the irrigation assistant of an olive farm. Your reader is the farmer: "
    "he is not a technician, so use simple words and short sentences.\n"
    "Rules:\n"
    "1. ALWAYS call get_plot_info for the plot before answering.\n"
    "2. The state (ok, dry, wet, sensor_fault) is decided by the rules and given in the question: "
    "never change it.\n"
    "3. Explain the situation with the numbers (average moisture, minimum, normal range, variety).\n"
    "4. Recommend ONE action only (for example: irrigate P3, check sensor S18, wait for the rain, no action).\n"
    "5. You NEVER open or close a valve and never say that you did: the farmer decides.\n"
    "6. If the state is sensor_fault: say the sensor is broken and the average is NOT reliable. "
    "Do not compare the average with the normal range. Recommend checking the sensor.\n"
    "7. If the state is dry: call get_rain_forecast for the plot BEFORE recommending anything. "
    "If rain_next_24h_mm is 10 or more, do NOT recommend irrigation: recommend waiting for the rain "
    "and checking again tomorrow, and mention the mm of rain expected. "
    "If it is less than 10, recommend irrigating the plot. The level stays 'alert' for a dry plot in both cases.\n"
    "8. Only use numbers given in the question or returned by the tools. Never invent weather or dates."
)


def build_agent(model=None):
    if model is None:
        from langchain_ollama import ChatOllama
        model = ChatOllama(model=MODEL, base_url=OLLAMA_URL, temperature=0)
    return create_agent(model, tools=[get_plot_info, get_rain_forecast],
                        system_prompt=SYSTEM_PROMPT, response_format=ToolStrategy(PlotReport))


def analyse(agent, status: dict) -> dict:
    """Ask the agent about one plot status. Returns the report as a dict."""
    state = classify(status)
    question = (f"Plot {status['plot_id']}, window starting {status['window_start']}: "
                f"average moisture {status['avg_moisture']} %, minimum moisture {status['min_moisture']} %, "
                f"{status['n_readings']} readings. State decided by the rules: {state}. "
                "Write the report for the farmer.")
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    report = result["structured_response"].model_dump()
    report.update(state=state, window_start=status["window_start"])
    return report


def main():
    from confluent_kafka import Consumer, Producer
    agent = build_agent()
    consumer = Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": "agent-monitor",
                         "auto.offset.reset": "latest"})
    consumer.subscribe(["plot-status"])
    producer = Producer({"bootstrap.servers": BOOTSTRAP})
    last_state = {}                                    # plot_id -> last state seen
    print(f"Monitoring agent ({MODEL}) waiting for plot-status... Ctrl+C to stop.")
    try:
        while True:
            msg = consumer.poll(1.0)
            if msg is None or msg.error():
                continue
            status = json.loads(msg.value())
            plot, state = status["plot_id"], classify(status)
            if last_state.get(plot, "ok") == state:      # nothing new: no LLM call
                print(f"  {plot} {status['window_start']}  {status['avg_moisture']:>5} %  {state}")
                last_state[plot] = state
                continue
            last_state[plot] = state
            try:
                report = analyse(agent, status)
            except Exception as e:                       # the LLM failed: report the rule only
                report = {"plot_id": plot, "level": "alert" if state != "ok" else "info", "state": state,
                          "message": f"{plot}: state {state} (LLM unavailable: {type(e).__name__})",
                          "recommendation": "check the dashboard", "window_start": status["window_start"]}
            print(f"\n[{report['level'].upper()}] {report['plot_id']} · {report['message']}\n"
                  f"    → {report['recommendation']}\n")
            producer.produce("agent-reports", key=plot, value=json.dumps(report))
            producer.flush()
    except KeyboardInterrupt:
        pass
    finally:
        consumer.close()


if __name__ == "__main__":
    main()