import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI


def _env(name, *fallback_names):
    for key in (name, *fallback_names):
        value = os.getenv(key)
        if value and value.strip():
            return value.strip()
    return None


load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env", override=False)


def get_llm():
    project_endpoint = _env("AZURE_AI_PROJECT_ENDPOINT", "FOUNDRY_PROJECT_ENDPOINT")
    base_url = _env("AZURE_OPENAI_ENDPOINT", "AZURE_AI_OPENAI_ENDPOINT")
    if not base_url and project_endpoint:
        base_url = project_endpoint.split("/api/projects/", 1)[0] + "/openai/v1"
    if base_url and not base_url.rstrip("/").endswith("/openai/v1"):
        base_url = base_url.rstrip("/") + "/openai/v1"

    api_key = _env("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY", "AZURE_API_KEY")
    model = _env(
        "AZURE_OPENAI_DEPLOYMENT",
        "AZURE_OPENAI_DEPLOYMENT_NAME",
        "OPENAI_MODEL",
        "MODEL_NAME",
    ) or "gpt-5.6-sol"
    print(f"Using model: {model}, base_url: {base_url},")
    if api_key and base_url:
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0,
        )

    if project_endpoint:
        raise RuntimeError(
            "Azure AI Foundry project endpoint is configured, but no API key is available. "
            "Set OPENAI_API_KEY or AZURE_OPENAI_API_KEY."
        )

    raise RuntimeError(
        "No valid AI credentials found. Set OPENAI_API_KEY or "
        "AZURE_OPENAI_API_KEY with AZURE_OPENAI_ENDPOINT."
    )


def main():
    print("Hello from langchain-course!")

    information = """
    Elon Reeve Musk FRS (/ˈiːlɒn/ EE-lon; born June 28, 1971) is a businessman, known for his leadership of Tesla, SpaceX, X (formerly Twitter), and the Department of Government Efficiency (DOGE). Musk has been the wealthiest person in the world since 2021; as of May 2025, Forbes estimates his net worth to be US$424.7 billion.

Born to a wealthy family in Pretoria, South Africa, Musk emigrated in 1989 to Canada. He received bachelor's degrees from the University of Pennsylvania in 1997 before moving to California, United States, to pursue business ventures. In 1995, Musk co-founded the software company Zip2. Following its sale in 1999, he co-founded X.com, an online payment company that later merged to form PayPal, which was acquired by eBay in 2002. That year, Musk also became an American citizen.

In 2002, Musk founded the space technology company SpaceX, becoming its CEO and chief engineer; the company has since led innovations in reusable rockets and commercial spaceflight. Musk joined the automaker Tesla as an early investor in 2004 and became its CEO and product architect in 2008; it has since become a leader in electric vehicles. In 2015, he co-founded OpenAI to advance artificial intelligence (AI) research but later left; growing discontent with the organization's direction and their leadership in the AI boom in the 2020s led him to establish xAI. In 2022, he acquired the social network Twitter, implementing significant changes and rebranding it as X in 2023. His other businesses include the neurotechnology company Neuralink, which he co-founded in 2016, and the tunneling company the Boring Company, which he founded in 2017.

Musk was the largest donor in the 2024 U.S. presidential election, and is a supporter of global far-right figures, causes, and political parties. In early 2025, he served as senior advisor to United States president Donald Trump and as the de facto head of DOGE. After a public feud with Trump, Musk left the Trump administration and announced he was creating his own political party, the America Party.

Musk's political activities, views, and statements have made him a polarizing figure, especially following the COVID-19 pandemic. He has been criticized for making unscientific and misleading statements, including COVID-19 misinformation and promoting conspiracy theories, and affirming antisemitic, racist, and transphobic comments. His acquisition of Twitter was controversial due to a subsequent increase in hate speech and the spread of misinformation on the service. His role in the second Trump administration attracted public backlash, particularly in response to DOGE.
    """

    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )
    llm = get_llm()
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()