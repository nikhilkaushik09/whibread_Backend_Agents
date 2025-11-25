# main_itinerary_agents.py
import json
from strands import Agent
from strands.models import BedrockModel

from memory_helper import get_last_k_turns

def get_customer_data(user_id):
    """Simulates fetching customer data from a database or external service."""
    file_path = f"{user_id}.json"
    with open(file_path, "r", encoding="utf-8") as f:
        MOCK_CUSTOMER_DATA = json.load(f)
    return MOCK_CUSTOMER_DATA

class ItineraryGenerator:
    def __init__(
        self,
        region: str,
        memory_id: str,
        session_id: str,
        actor_id: str,
        session_manager,  # AgentCoreMemorySessionManager
    ):
        self.region = region
        self.memory_id = memory_id
        self.session_id = session_id
        self.actor_id = actor_id
        self.session_manager = session_manager

        # Bedrock model (Claude via Bedrock)
        self.model_id = "anthropic.claude-3-5-sonnet-20240620-v1:0"
        self.llm_model = BedrockModel(
            model_id=self.model_id,
            temperature=0.2,
            max_tokens=8192,
        )

        # Attach session_manager so Strands auto-persist/retrieve memory
        self.concierge_agent = Agent(
            name="ConciergeAgent_Itinerary",
            system_prompt=self._system_prompt_skeleton(),  # initial skeleton; we add specifics per request
            model=self.llm_model,
            session_manager=self.session_manager,
        )

    def _load_customer_data(self, user_id):
        print(f"User id: {user_id}")
        data_root = get_customer_data(user_id)
        data = data_root.get(user_id)
        if not data:
            raise ValueError(f"Customer ID {user_id} not found in dataset.")
        return data

    def _recent_conversation(self, max_pairs=3):
        # Optional telemetry: Strands uses memory automatically, but we can log last K turns for visibility.
        try:
            lines = get_last_k_turns(
                region=self.region,
                memory_id=self.memory_id,
                actor_id=self.actor_id,
                session_id=self.session_id,
                k=max_pairs * 2,
            )
            return lines
        except Exception:
            return []

    def _system_prompt_skeleton(self) -> str:
        # A base prompt used to initialize the agent; request-specific data is appended per call.
        return (
            "You are an expert AI Travel Planner. Use customer preferences and the latest conversation context. "
            "Use all you know about the user to provide helpful responses.\n"
            "Return only a single JSON object rooted under 'itinerary'."
        )

    def generate_itinerary(self, user_query: str, user_id: str):
        # 1) Load customer data
        customer_data = self._load_customer_data(user_id)
        preferences = ", ".join(customer_data["customer_summary"]["preferences_activity"])
        check_in = customer_data["booking_details"]["check_in"]
        check_out = customer_data["booking_details"]["check_out"]        
       
        
        # 2) (Optional) Build a human-readable memory context for prompt clarity/logging
        recent_turns = self._recent_conversation(max_pairs=3)
        print("recent_turns : ",recent_turns)
        if recent_turns:
            print("=== Memory Context Injected ===")
            for t in recent_turns:
                print(" -", t)
            print("=== End Memory Context ===")
            memory_context_block = "**Recent Conversation (last 3 turns):**\n" + "\n".join(f"- {t}" for t in recent_turns) + "\n"
        else:
            print("=== No recent memory available ===")
            memory_context_block = "(No recent memory available.)"

        # 3) JSON template (unchanged)
        TEMPLATE_JSON = """
        {
        "itinerary": {
        "userId": "<string>",
        "userName": "<string, optional>",
        "startDate": "<string, ISO 8601 date, e.g., '2025-11-20'>",
        "endDate": "<string, ISO 8601 date, e.g., '2025-11-28'>",
        "days": [
        {
            "day": "<number, e.g., 1>",
            "date": "<string, ISO 8601 date, e.g., '2025-11-20'>",
            "title": "<string, e.g., 'Arrival & Relaxation'>",
            "items": [
            {
            "itemId": "<string, e.g., 'item-1'>",
            "title": "<string, e.g., 'Spa Access'>",
            "description": "<string>",
            "category": "<string, 'wellness'|'activity'|'dining'|'cultural'|'shopping'|'nightlife'>",
            "scheduledDateTime": "<string, dd-mm-yyyy HH:MM:SS>",
            "duration": "<number, minutes>",
            "location": { "name": "<string>", "address": "<string, optional>", "distance": "<string, optional>" },
            "status": "<string, 'suggested'|'confirmed'|'cancelled'>",
            "priority": "<string, 'high'|'medium'|'low'>",
            "pricing": { "estimatedCost": "<number>", "currency": "<string, e.g., 'GBP'>", "priceRange": "<string, 'free'|'budget'|'moderate'|'expensive'|'luxury'>" },
            "aiGenerated": true
            }
            ]
        }
        ],
        "statistics": { "totalItems": "<number>", "completedItems": 0, "totalEstimatedCost": "<number>", "currency": "<string, e.g., 'GBP'>" },
        "aiSuggestions": ["<string>", "<string>"],
        "preferences": ["<string>", "<string>"],
        "message": "<string, Formal response to user>"
        }
        }
        """

        # 4) Compose request-specific system prompt (Strands caches system prompt per agent)
        system_prompt = f"""
        You are an expert AI Travel Planner. Use customer preferences and the latest conversation context.
        Use all you know about the user to provide helpful responses.

        {memory_context_block}

        Constraints:
        - Create a detailed travel itinerary spanning the user's stay duration (from check-in to the day before check-out).
        - Prioritize activities that match the customer's preferences and utilize available offers.
        - Respect any additional constraints from the user's query (free services, time-of-day preferences, distance, budget, offers filters).
        - Do NOT suggest attractions like museums/theme parks more than once across different days unless strongly justified.
        - Amenities (gym, spa, sauna) may repeat if context permits.
        - Provide a user friendly formal response in "message" field within "Template Json" that would print in the virtual chat.

        Return only a single JSON object rooted under 'itinerary'.

        {TEMPLATE_JSON}
        """

        # 5) Update the agent’s system prompt for this call (optional rebind)
        self.concierge_agent.system_prompt = system_prompt

        # 6) Build the user prompt with customer context
        user_prompt = f"""
        **User Query:** "{user_query}"

        **Customer Data:**
        - User ID: {user_id}
        - Name: {customer_data["customer_summary"]["full_name"]}
        - Preferences: {preferences}
        - Booking Dates: {check_in} to {check_out}
        - Hotel Name: {customer_data["booking_details"]["property_name"]}
        - Hotel Facilities: {', '.join(customer_data["property_facilities"])}
        - Nearby Attractions & Offers: {json.dumps(customer_data["filtered_attractions"], indent=2)}

        **Mandatory Itinerary Structure (Output ONLY the JSON object):**
        ```json
        """

        # 7) Invoke Strands Agent
        # NOTE: Because session_manager is attached, Strands will automatically:
        #   - Record the USER message turn
        #   - Produce the ASSISTANT response
        #   - Persist both turns in AgentCore Memory for this actor+session
        agent_response = self.concierge_agent(user_prompt)

        # 8) Extract text payload
        mock_response_text = agent_response.to_dict()["message"]["content"][0]["text"]

        # 9) Return JSON string (the entrypoint parses it to dict)
        return mock_response_text