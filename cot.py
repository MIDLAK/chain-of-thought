import os
from dotenv import load_dotenv
from pathlib import Path
import yaml

from langchain_gigachat.chat_models import GigaChat
from langchain_core.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough

load_dotenv()

# инициализация модели (можно выбрать любую совместимую с LangChain LLM)
llm = GigaChat(
    credentials=os.getenv("LLM_AUTH_TOKEN"),
    scope="GIGACHAT_API_PERS",
    model="GigaChat-2-Pro",
    verify_ssl_certs=False,
    timeout=600,
)

# загружаю промпты
prompts_path = Path("prompts.yaml")
with prompts_path.open("r", encoding="utf-8") as f:
    prompts = yaml.safe_load(f)

BASELINE_PROMPT = prompts["baseline"]["template"]
VERIFICATION_QUESTION_PROMPT = prompts["verification_questions"]["template"]
VERIFICATION_QUESTION_ANSWER_PROMPT = prompts["verification_answer"]["template"]
FINAL_ANSWER_PROMPT = prompts["final_answer"]["template"]


# формирую шаблоны и пайплайн прогона базового шаблона через LLM
baseline_response_prompt_template = PromptTemplate.from_template(BASELINE_PROMPT)
baseline_response_chain = baseline_response_prompt_template | llm | StrOutputParser()


# формирую цепочку для генерации уточняющих вопросов
varification_question_generation_prompt_template = PromptTemplate.from_template(VERIFICATION_QUESTION_PROMPT)
varification_question_generation_chain = varification_question_generation_prompt_template | llm | StrOutputParser()

# вношу уточняющие вопросы в модель
base_verificatoin_prompt_template = PromptTemplate.from_template(VERIFICATION_QUESTION_ANSWER_PROMPT)
base_verification_chain = base_verificatoin_prompt_template | llm | StrOutputParser()

# ответ на каждый из поставленных вопросов отдельно
# TODO: очень сложно выглядит, нужно порефакторить (vakaluga@ya.ru)
verification_chain = RunnablePassthrough.assign(
    split_questions=lambda x: x['verification_questions'].split("\\n")
) | RunnablePassthrough.assign(
    answers = (lambda x: [{"input": q, "chat_history": []} for q in x['split_questions']]) | base_verification_chain.map()
) | (lambda x: "\\n".join(["Question: {} Answer: {}\\n".format(question, answer) for question, answer in zip(x['split_questions'], x['answers'])]))

# формирую объединяющую вопросы и ответы цепочку размышлений
final_answer_prompt_template = PromptTemplate.from_template(FINAL_ANSWER_PROMPT)
final_answer_chain = final_answer_prompt_template | llm | StrOutputParser()

# соединение всех цепочек в единый пайплайн
chain = RunnablePassthrough.assign(
    base_response=baseline_response_chain
) | RunnablePassthrough.assign(
    verification_questions = varification_question_generation_chain
) | RunnablePassthrough.assign(
    verification_answers = verification_chain
) | RunnablePassthrough.assign(
    final_answer = final_answer_chain
)

# цикл ввода запросов пользователем
while True:
    user_input = input("Пользователь: ")
    
    if user_input.lower() == "пока":
        print("До свидания!")
        break
    
    try:
        response = chain.invoke({"query": user_input})
        print(f"LLM: {response}")
    except Exception as ex:
        print(f"Ошибка при обработке запроса, возможно, истёк токен: {ex}")
