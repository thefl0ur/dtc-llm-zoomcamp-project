import json
import os
import re
import sys
from collections import Counter

from dotenv import load_dotenv
from tqdm import tqdm

from rag_app.core import build_promt
from rag_app.llm_client import LlmClient
from rag_app.retriaval import Retreival

USE_ALT_LLM_JUDGE = False

load_dotenv()

client_retrieval = Retreival(
    url=os.getenv("QANDRANT_URL"),
    collection_name=os.getenv("COLLECTION_NAME"),
)
client_llm = LlmClient(
    api_key=os.getenv("OPENAI_API_KEY"),
    url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
)

all_points = client_retrieval.get_all()
print(f"Fetched {len(all_points)} points.")

prompt_template = """
You are a user of a cookbook and food recipe assistant.

Your task:
Generate up to 5 realistic, natural questions that a user might ask about the following recipe.

Guidelines:
1. Each question must clearly mention the full recipe name — never use "this recipe", "it", or pronouns to refer to the recipe.
   Good example: “How long does it take to make Spaghetti Carbonara?”
   Not allowed: “How long does it take to make this?”
2. Use a variety of question types, including:
   - Questions about how to cook, prepare, or serve the recipe.
   - Questions related to the recipe’s **category** or **keywords** (e.g. “What are other vegan dessert recipes like Chocolate Avocado Mousse?”).
   - Questions about **nutrition**, **time**, or **ingredients**.
   - Optional: comparisons or substitutions relevant to the recipe.
3. Questions should be clear, concise, and specific - avoid generic or incomplete questions.
4. Avoid copying sentences directly from the recipe description or instructions.
5. Return only valid JSON object, containig list of string, as plain text - no markdown, code blocks, or commentary.
   Good Example: {{"questions": ["question1", "question2", "questionN"]}}
   Not allowed: {{"questions": ["question1", "question2", "questionN"}}

Recipe data:
Name: {Name}
Description: {Description}
RecipeCategory: {RecipeCategory}
RecipeInstructions: {RecipeInstructions}
Keywords: {Keywords}
TotalTime: {TotalTime}
Calories: {Calories}
FatContent: {FatContent}
SugarContent: {SugarContent}
ProteinContent: {ProteinContent}
""".strip()


def generate_questions(doc):
    prompt = prompt_template.format(**doc)

    response = client_llm.ask(prompt)
    json_response = re.sub(r"^```(?:json)?|```$", "", response).strip()

    data = json.loads(json_response)

    return data["questions"]


possible_question = []
print("Generating questions...")
for rec in tqdm(all_points):
    questions = []
    for _ in range(3):  # fail proof
        try:
            questions = generate_questions(rec.payload)
            break
        except Exception:
            print(f"failted to generate question for {rec.id}")

    for q in questions:
        possible_question.append((rec.id, q))

if not possible_question:
    print("Failed to generate any data for evaluaion")
    sys.exit(1)


def hit_rate(relevance_total):
    cnt = 0

    for line in relevance_total:
        if True in line:
            cnt = cnt + 1

    return cnt / len(relevance_total)


def mrr(relevance_total):
    total_score = 0.0

    for line in relevance_total:
        for rank in range(len(line)):
            if line[rank] == True:
                total_score = total_score + 1 / (rank + 1)

    return total_score / len(relevance_total)


def evaluate(ground_truth, search_function):
    relevance_total = []

    for question in tqdm(ground_truth):
        doc_id = question[0]
        results = search_function(question[1])
        relevance = [d.id == doc_id for d in results]
        relevance_total.append(relevance)

    return {
        "hit_rate": hit_rate(relevance_total),
        "mrr": mrr(relevance_total),
    }


print("Calculatig retrieval quality...")
res = evaluate(possible_question, client_retrieval.search)
print(res)

# ## LLM EVAL

judge_template = """
You are an expert evaluator for a RAG system.
Your task is to analyze the relevance of the generated answer to the given question.
Based on the relevance of the generated answer, you will classify it
as "NON_RELEVANT", "PARTLY_RELEVANT", or "RELEVANT".

Here is the data for evaluation:

Question: {question}
Generated Answer: {answer_llm}

Please analyze the content and context of the generated answer in relation to the question
and provide your evaluation in one of the next words:NON_RELEVANT, PARTLY_RELEVANT, RELEVANT
""".strip()


def ask_judge(client, question_data, rag_result):
    prompt = judge_template.format(
        question=question_data[1],
        answer_llm=rag_result,
    )
    return client.ask(prompt)


def llm_eval(tag, llm_client):
    judge_results = []
    print(f"Judging RAG output with {tag}")
    for question in tqdm(possible_question):
        try:
            context = client_retrieval.search(question[1])
            full_promt = build_promt(question[1], context)
            rag_result = client_llm.ask(full_promt)
            junge_result = ask_judge(llm_client, question, rag_result)

            judge_results.append((question[0], question[1], rag_result, junge_result))
        except Exception:
            continue

    if not judge_results:
        print("LLM-as-judge failed to generate data!")
        sys.exit(1)

    full_eval = Counter([x[3] for x in judge_results])
    print("RAG scores for full corpus")
    print(full_eval)

    filtered_eval = Counter(
        [x[3] for x in judge_results if not x[2].lower().startswith("maybe")]
    )
    print("RAG scores for filtered corpus (only when LLM have what to say)")
    print(filtered_eval)

llm_eval("primary model (same as app)", client_llm)

if USE_ALT_LLM_JUDGE:
    client_llm_alt = LlmClient(
        api_key=None,
        url= "http://localhost:8090/v1",
        model="QWEN",
    )
    print()
    llm_eval("alt model (Qwen3-1.7B-Q4_K_S)", client_llm_alt)