from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

model1 = ChatOpenAI(model="gpt-3.5-turbo")
model2 = ChatAnthropic(model="claude-2")

prompt1 = PromptTemplate(
    tempalate="Generate short and simple notes from the following test \n {text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="Generate 5 short question and answer from the following text \n {text}",
    input_variables=["text"]
)

prompt3 = PromptTemplate(
    template = "Merge the following notes and question answer pairs into a single text \n Notes: {notes} \n Question Answer Pairs: {qa_pairs}",
    input_variables=["notes", "qa_pairs"]
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model1 | parser,
    'qa_pairs': prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

text = """
As an example, an analyst may want to know how the movement of the market affects the price of ExxonMobil (XOM). In this case, the linear equation will have the value of the S&P 500 index as the independent variable, or predictor, and the price of XOM as the dependent variable.
In reality, multiple factors predict the outcome of an event. The price movement of ExxonMobil, for example, depends on more than just the performance of the overall market.
Other predictors, such as the price of oil, interest rates, and the price movement of oil futures, can affect the price of Exxon Mobil (XOM) and the stock prices of other oil companies. To understand a relationship in which more than two variables are present, MLR is used.
MLR is used to determine a mathematical relationship among several random variables. In other words, MLR examines how multiple independent variables are related to one dependent variable.
Once each of the independent factors has been determined to predict the dependent variable, the information on the multiple variables can be used to create an accurate prediction of the level of effect they have on the outcome variable. The model creates a relationship in the form of a straight line (linear) that best approximates all the individual data points.
Referring to the MLR equation above, in our example:
The multiple regression model allows an analyst to predict an outcome based on information provided on multiple explanatory variables.
Still, the model is not always perfectly accurate, as each data point can differ slightly from the outcome predicted by the model. The residual value, E, which is the difference between the actual outcome and the predicted outcome, is included in the model to account for such slight variations.
We ran our XOM price regression model through a statistics computation software. It returned this output:
"""

result = chain.invoke({'text': text})

print(result)