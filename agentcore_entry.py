# agentcore_entrypoint.py
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from main_concierge_agent import ItineraryGenerator
from memory_helper import build_session_manager
from intentAgent import IntentClassifier
import uuid
import os
import json

app = BedrockAgentCoreApp()

# === CONFIG ===
REGION = os.getenv("AWS_REGION", "eu-central-1")
MEMORY_ID = os.getenv("AGENTCORE_MEMORY_ID", "hotelConciergeAgent_mem-2iEeg97mOP")  # your memory id

@app.entrypoint
def invoke(payload):
    """
    Expected payload:
    {
      "userId": "CUST5001",
      "user_query": "Please plan my day with free outdoor activities and sauna at night.",
      "conversationId": "chat-123"  # optional but recommended (stable per chat thread)
    }
    """
    user_id = payload.get("userId")
    user_query = payload.get("user_query")
    conversation_id = payload.get("conversationId") or payload.get("sessionId")
    if not user_id or not user_query:
        return {"error": "Missing 'userId' or 'user_query' in payload."}

    # If the client didn't provide a conversationId, create one per chat thread.
    if not conversation_id:
        conversation_id = f"{user_id}_{uuid.uuid4().hex[:11]}"

    # Build Strands session manager bound to AgentCore Memory for this user+session
    session_manager_intent_agent = build_session_manager(
        region=REGION,
        memory_id=MEMORY_ID,
        actor_id=user_id,
        session_id=conversation_id,
    )

    session_manager_itinerary_agent = build_session_manager(
        region=REGION,
        memory_id=MEMORY_ID,
        actor_id=user_id,
        session_id=conversation_id,
    )

    # Add a call for intent detection agent
    # output: intent name(within json output)
    intent = IntentClassifier(user_query=user_query, 
                              session_manager=session_manager_intent_agent,
                            )
    intent_result = intent.classify_intent(user_query)
    print("Intent result:", intent_result)

    intent_json = json.loads(intent_result)
    intent_type = intent_json.get("intent")
    # intent_message = intent_result.get("message")
    if intent_type == "itinerary_planning" or "preference_sharing":
        # Call the itinerary generator
        try:
            generator = ItineraryGenerator(
                region=REGION,
                memory_id=MEMORY_ID,
                session_id=conversation_id,
                actor_id=user_id,
                session_manager=session_manager_itinerary_agent,
            )
            result_json_str = generator.generate_itinerary(user_query, user_id)
            # Itinerary is returned as a JSON string by the agent → parse to dict for API response
            generated_itinerary = json.loads(result_json_str)
            return generated_itinerary
        except Exception as e:
            return {"error": f"Failed to generate itinerary: {str(e)}"}
    else:
        try:
            return intent_result
        except Exception as e:
            return {"error": f"Failed to identify any intent: {str(e)}"}

if __name__ == "__main__":
    app.run()