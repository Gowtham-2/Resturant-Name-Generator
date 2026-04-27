from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain, SequentialChain

def generate_resturant_name_and_items(cuisine):
    #Load Ollama model
    llm=OllamaLLM(model="llama3.2:1b")

    #Chain-1:Resturant Name
    prompt_template_name=PromptTemplate(
        input_variables=['cuisine'],
        template="I want to open a resturant for {cuisine} food. Suggest a fancy name for this"
    )
    name_chain=LLMChain(
        llm=llm,
        prompt=prompt_template_name,
        output_key="resturant_name"
    )

    #Chain-2:Menu Items
    prompt_template_items=PromptTemplate(
        input_variables=['resturant_name'],
        template="""Suggest some menu items for {resturant_name}. Return it as a comma separated values"""
    )
    food_items_chain=LLMChain(
        llm=llm,
        prompt=prompt_template_items,
        output_key="menu_items"
    )

    chain=SequentialChain(
        chains=[name_chain,food_items_chain],
        input_variables=['cuisine'],
        output_variables=['resturant_name','menu_items']
    )

    response=chain.invoke({'cuisine':cuisine})
    return response

if __name__=="__main__":
    print(generate_resturant_name_and_items("Italian"))