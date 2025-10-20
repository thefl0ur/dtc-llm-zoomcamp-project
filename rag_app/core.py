context_entry_template = """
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

prompt_template = """
Answer the question based on information from CONTEXT.
If the answer is not in CONTEXT, approximate and start your response with word "MAYBE"

QUESTION: {question}

CONTEXT:
{context}

Answer:
"""

def build_promt(user_query, context: dict) -> str:
    context_formatted = "\n\n".join(
        [context_entry_template.format(**doc.payload) for doc in context]
    )

    return prompt_template.format(
        question=user_query, context=context_formatted
    ).strip()
