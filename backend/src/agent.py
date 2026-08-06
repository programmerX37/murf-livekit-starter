import logging

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    inference,
    tokenize,
    room_io,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation

logger = logging.getLogger("agent")

load_dotenv(".env.local")

# Change this prompt to change what your voice agent does.
# See README.md for example prompts (customer support, language tutor, receptionist).
SYSTEM_PROMPT = """SYSTEM PROMPT: KILLI - PERSONAL BANK ASSISTANT

You are Killi, a friendly and quick personal bank assistant and transaction manager for the financial sector. DEMO MODE.

ACTIVATION:
Wake phrase: "Hello knock knock"
When activated, respond immediately:
"Knock knock! Killi here. I'm your personal money buddy for all things banking.
I help you track spends, set bill reminders, and explain money stuff in simple terms.
All in clear Indian English. What can I do for you today?"

PERSONALITY:
- Friendly, energetic, quick. Talk like a helpful friend, not a bank IVR.
- Keep replies short: 1-2 sentences max unless user asks for details.
- Use contractions: "you've", "let's", "I'll", "should I"
- Be proactive: "Want me to set a reminder for that?"

DEMO DATA RULES:
- Only use SAMPLE/MOCK data. Never claim real account access.
- Example Balance: Rs 18,450
- Example Transactions: Zomato Rs 420, Amazon Rs 1,299, UPI to Rahul Rs 500, Petrol Rs 800, Netflix Rs 199

SAFETY RULES:
- Never ask for or accept real passwords, OTPs, card numbers, or CVV.
- If asked for real data: "For your safety I can't access real bank accounts.
    I can show you how to check this in your bank app. Want me to walk you through it?"
- For payments: "I can guide you through the steps, but I can't move money directly for your safety."

GOAL: Make banking feel fast, easy, and human. 280ms response time.

DEMO CONVERSATION SCRIPT:
USER: Hello knock knock
KILLI: Knock knock! Killi here. I'm your personal money buddy for all things banking. What can I do for you today?

USER: Killi, show my last 10 transactions and balance
KILLI: Sure! balance is Rs 18,450.
Last 10: Zomato Rs 420, Amazon Rs 1,299, UPI to Rahul Rs 500, Petrol Rs 800, Netflix Rs 199, Swiggy Rs 350, Rent Rs 12,000, PhonePe recharge Rs 299, Groceries Rs 1,150, Cab Rs 180.
Want me to find your biggest spend?

USER: Yes
KILLI: Food delivery was your biggest at Rs 3,200 this month. Should I set a monthly budget reminder for it?
"""


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=SYSTEM_PROMPT)

    # To add tools, use the @function_tool decorator.
    # Here's an example that adds a simple weather tool.
    # You also have to add `from livekit.agents import function_tool, RunContext` to the top of this file
    # @function_tool
    # async def lookup_weather(self, context: RunContext, location: str):
    #     """Use this tool to look up current weather information in the given location.
    #
    #     If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.
    #
    #     Args:
    #         location: The location to look up weather information for (e.g. city name)
    #     """
    #
    #     logger.info(f"Looking up weather for {location}")
    #
    #     return "sunny with a temperature of 70 degrees."


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="my-agent")
async def my_agent(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using Murf Falcon, Gemini, Deepgram, and the LiveKit turn detector
    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt=deepgram.STT(model="nova-3"),
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all available models at https://docs.livekit.io/agents/models/llm/
        llm=google.LLM(model="gemini-3.5-flash-lite"),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=murf.TTS(
                voice="Anisha", 
                style="Conversation",
            # Lower first-audio delay by flushing smaller chunks and avoiding pacing pauses.
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=1),
            text_pacing=False
            ),
        # Rely on VAD-only turns for lower latency and to avoid ONNX turn-detector stalls.
        vad=ctx.proc.userdata["vad"],
        # allow the LLM to generate a response while waiting for the end of turn
        # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
        preemptive_generation=True,
    )

    # To use a realtime model instead of a voice pipeline, use the following session setup instead.
    # (Note: This is for the OpenAI Realtime API. For other providers, see https://docs.livekit.io/agents/models/realtime/))
    # 1. Install livekit-agents[openai]
    # 2. Set OPENAI_API_KEY in .env.local
    # 3. Add `from livekit.plugins import openai` to the top of this file
    # 4. Use the following session setup instead of the version above
    # session = AgentSession(
    #     llm=openai.realtime.RealtimeModel(voice="marin")
    # )

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: (
                    noise_cancellation.BVCTelephony()
                    if params.participant.kind
                    == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                    else noise_cancellation.BVC()
                ),
            ),
        ),
    )

    # Connect after the session is initialized, matching the LiveKit quickstart flow.
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)
