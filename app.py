import streamlit as st
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain import PromptTemplate
from langchain.chains import LLMChain


def get_answer(expert, input_message):
    
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if not openai_api_key:
        st.error("OpenAI APIキーが設定されていません。環境変数を確認してください。")
        return "APIキーが設定されていません。"  
    
    template = """
    あなたは{expert}です。
    ユーザーの質問に対して、専門的な知識と経験を活かして、適切なアドバイスを提供してください。
    回答は、ユーザーが理解しやすいように、明確で具体的なものにしてください。また、文字数は500文字以内に収めてください。
    会話履歴:
    {chat_history}
    入力: {input}
    出力:
    """
    prompt = PromptTemplate(
        input_variables=["chat_history", "input", "expert"],
        template=template
    )
    
    llm = ChatOpenAI(
        model_name="gpt-4o-mini", 
        temperature=0.5
        )

    if "memory" not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="input" 
        )

    chain = LLMChain(
        llm=llm,
        prompt=prompt,
        memory=st.session_state.memory,
        verbose=True
        )

    result = chain.run(input=input_message, expert=expert)

    return result

###########################################################
# Main処理
###########################################################
# envファイルから OpenAI APIキーを読み込む
import os
from dotenv import load_dotenv
load_dotenv()
    
st.title("あなたのお悩み解決します！")
st.subheader("相談員を選択し、相談内容を入力してください。")

selected_item = st.radio(
    "相談したい専門家を選んでください。",
    ["キャリアアドバイザー", "起業コンサルタント"]
)

input_message = st.text_input(label="相談内容をこちらに入力してください。")


st.divider()

if st.button("実行"):
    st.divider()

    # 相談内容が未入力の場合、エラーを表示
    if not input_message:
        st.error("相談内容を入力してから「実行」ボタンを押してください。")
        st.stop()
    st.success("相談内容を受け付けました。")
    
    # get_answer関数を呼び出して回答を取得
    answer = get_answer(selected_item, input_message)  
    st.write("回答:", answer)
    
