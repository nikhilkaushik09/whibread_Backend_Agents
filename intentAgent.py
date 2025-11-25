import json
from strands import Agent
from strands.models import BedrockModel

class IntentClassifier:
    def __init__(
        self,
        user_query: str,
        session_manager,  # AgentCoreMemorySessionManager
    ):
        self.user_query = user_query
        self.session_manager = session_manager

        # Bedrock model (Claude via Bedrock)
        self.model_id = "anthropic.claude-3-5-sonnet-20240620-v1:0"
        self.llm_model = BedrockModel(
            model_id=self.model_id,
            temperature=0.2,
            max_tokens=1000,
        )

        # Attach session_manager so Strands auto-persist/retrieve memory
        self.intent_agent = Agent(
            name="IntentAgent_Classifier",
            # system_prompt=self.system_prompt,  # initial skeleton; we add specifics per request
            model=self.llm_model,
            session_manager=self.session_manager,
        )

    # def _system_prompt_skeleton(self) -> str:
    #     # A base prompt used to initialize the agent; request-specific data is appended per call.
    #     return (
    #         "You are an expert AI Travel Planner. Use customer preferences and the latest conversation context. "
    #         "Use all you know about the user to provide helpful responses.\n"
    #         "Return only a single JSON object rooted under 'itinerary'."
    #     )

    def classify_intent(self, user_query: str):

        # 4) Compose request-specific system prompt (Strands caches system prompt per agent)
        system_prompt = """
        You are an intent classification assistant. Your job is to analyze the user’s query and return ONLY a valid JSON object with a single key "intent" whose value is one of the following categories:
        - "booking_request" - Queries about making, modifying, or canceling a booking (e.g., reserve a room, change dates).
        - "information_request" - Queries asking for general information (e.g., hotel facilities, check-in time, policies).
        - "itinerary_planning" - Queries asking to plan, modify, or suggest activities, schedules, or day plans.
        - "complaint_feedback" - Queries expressing dissatisfaction, complaints, or providing feedback.
        - "greeting_casual" - Greetings or casual conversation (e.g., hello, how are you?).
        - "preference_sharing" - User shares personal likes/dislikes or preferences (e.g., I love spa, prefer vegetarian meals).
        - "restaurant_recommendation" - Queries asking for dining or restaurant suggestions.
        - "generic_request" - Queries that does not fit any of the other classified intents.

        **Rules:**
        - Output MUST be valid JSON: {"intent": "one of the above values", "message": "short response based on user query and intent classified"}.
        - Do NOT include any extra text, explanation, or keys.
        - If the query is ambiguous, choose the most likely category based on context.

        Example_1:
        User: "Can you plan a 3-day itinerary for me?"
        Output: {
                    "intent": "itinerary_planning",
                    "message": "Perfect! Next I'll be preparing your personalized itinerary."
                }
        
        Example_2:
        User: "Can you show my preferences?"
        Output: {
                    "intent": "preference_sharing",
                    "message": "Here you go, these are your listed preferences"."
                }
        """

        # 5) Update the agent’s system prompt for this call (optional rebind)
        self.intent_agent.system_prompt = system_prompt

        # 6) Build the user prompt with customer context
        user_prompt = f"""
        **User Query:** "{user_query}"
        """

        # 7) Invoke Strands Agent
        # NOTE: Because session_manager is attached, Strands will automatically:
        #   - Record the USER message turn
        #   - Produce the ASSISTANT response
        #   - Persist both turns in AgentCore Memory for this actor+session
        agent_response = self.intent_agent(user_prompt)

        # 8) Extract text payload
        intent_response_text = agent_response.to_dict()["message"]["content"][0]["text"]

        # 9) Return JSON string (the entrypoint parses it to dict)
        return intent_response_text