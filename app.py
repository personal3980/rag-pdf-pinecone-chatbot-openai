"""Start with: streamlit run app.py"""
import streamlit as st
from src.chat import answer_question
from src.config import load_settings
from src.services import Services

st.set_page_config(page_title='PDF Context Chatbot', page_icon='📚')
st.title('📚 PDF Context Chatbot')
st.caption('Answers from your indexed PDFs, with source excerpts. Ask complete, standalone questions.')


@st.cache_resource
def connect():
    services = Services(load_settings())
    services.validate_index()
    return services


try:
    services = connect()
except ValueError as error:
    st.error(str(error))
    st.stop()
except Exception:
    st.error('Cannot connect. Check your .env credentials, Pinecone index, and network connection.')
    st.stop()

with st.sidebar:
    st.header('Knowledge base')
    st.write('Run `python ingest.py` after adding PDFs.')
    st.caption(f'Namespace: {services.settings.namespace}')
    if st.button('Clear conversation'):
        st.session_state.messages = []
        st.rerun()

if 'messages' not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    if sources:
        with st.expander('View source excerpts'):
            for source in sources:
                st.write(f"[{source['id']}] {source['source']} — page {source['page']}")
                st.text(source['text'])


for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        show_sources(message.get('sources', []))

if question := st.chat_input('Ask a question about your PDFs', max_chars=4000):
    st.session_state.messages.append({'role': 'user', 'content': question})
    with st.chat_message('user'):
        st.write(question)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Searching the PDFs…'):
                answer, sources = answer_question(services, question)
            st.markdown(answer)
            show_sources(sources)
            st.session_state.messages.append({
                'role': 'assistant', 'content': answer, 'sources': sources,
            })
        except Exception:
            st.error('Request failed. Check API quota, credentials, and connectivity, then try again.')
