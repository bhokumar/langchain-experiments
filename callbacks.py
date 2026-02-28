from langchain_core.callbacks import BaseCallbackHandler

class AgentCallbackHandler(BaseCallbackHandler):
    """Custom callback handler to log intermediate steps of the agent."""

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id = None, tags = None, metadata = None, **kwargs):
        print(f"LLM started with prompts: {prompts}")
    
    def on_llm_end(self, response, *, run_id, parent_run_id = None, tags = None, metadata = None, **kwargs):
        print(f"LLM finished with response: {response}")

    def on_agent_action(self, action, observation, **kwargs):
        print(f"Agent took action: {action}")
        print(f"Observation: {observation}")

    def on_agent_finish(self, finish, **kwargs):
        print(f"Agent finished with output: {finish.return_values['output']}")