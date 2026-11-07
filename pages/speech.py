import streamlit as st
from PIL import Image
import speech_recognition as sr
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
import base64
import time

def app():
    if 'shared_text' not in st.session_state:
        st.session_state.shared_text = ""
    
    model = {
        'English': 'en_core_web_sm',
        'French': 'fr_core_news_sm',
        'Portuguese': 'pt_core_news_sm',
        'Spanish': 'es_core_news_sm'
    }

    # sumy summarizer
    def sumy_summarizer(docx):
        parser = PlaintextParser.from_string(docx, Tokenizer("english"))
        lex_summarizer = LexRankSummarizer()
        summary = lex_summarizer(parser.document, 3)
        summary_list = [str(sentence) for sentence in summary]
        result = ' '.join(summary_list)
        return result

    def read_audio(filename):
        audio_created = open(filename, 'rb')
        audio_bytes = audio_created.read()
        st.audio(audio_bytes, format='audio/ogg')

    st.write("""
    # Speech to text
    Speech to text (STT) software is a type of assistive technology program that converts words that are spoken 
    aloud to electronic written text to support increased demonstration of learning and independence.
    """)

    image = Image.open('images/speech-to-text.png')
    st.image(image)

    upload = 'Upload audio'
    record = 'Record audio'
    method = [upload, record]
    option = st.radio('Speech method', method)

    if option == upload:
        # Upload speech
        fileUp = st.file_uploader("Upload your speech (WAV file)", type=["wav"])
        
        # Reading WAV file
        if fileUp is not None:
            name_fileUp = fileUp.name
        
            # Save it to disk so the audio player can find it
            with open(name_fileUp, "wb") as f:
                f.write(fileUp.getbuffer())

            read_audio(name_fileUp)
            r = sr.Recognizer()

            # Text downloader
            timestr = time.strftime("%Y%m%d-%H%M%S")
        
            def text_downloader(raw_text):
                b64 = base64.b64encode(raw_text.encode()).decode()
                new_filename = "text_file_{}_.txt".format(timestr)
                href = f'<a href="data:file/txt;base64,{b64}" download="{new_filename}"> Download text </a>'
                st.markdown(href, unsafe_allow_html=True)
            
            with sr.AudioFile(name_fileUp) as source:
                audio_data = r.record(source)
                try:
                    textSpeech = r.recognize_google(audio_data)
                    st.success(textSpeech)
                    text_downloader(textSpeech)
                    if st.button("Use this text in other tools"):
                        st.session_state.shared_text = textSpeech
                        st.success("Sent to shared workspace text. Open Translation or Emotion tab.")

                    # Text Summarization
                    if st.button("Text Summarization"):    
                        st.text("Using Sumy..")
                        summary_result = sumy_summarizer(textSpeech)
                        st.success(summary_result)
                except Exception as e:
                    st.error(f"Could not recognize speech: {e}")

    
    elif option == record:
        from threading import Thread
        from streamlit.runtime.scriptrunner import add_script_run_ctx
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        language = st.selectbox('Choose language', help='Choose the language you want to speak to the mic', options=('English', 'French'))
        if language == 'French':
            language = "fr-FR"
        else:
            language = 'en-US'

        duration = st.slider('Choose speaking duration (seconds)', min_value=10, max_value=60, value=10, step=10, help='Choose how long to record your voice')

        # Add timestr here so the text downloader has access to it!
        timestr = time.strftime("%Y%m%d-%H%M%S")

        def text_downloader(raw_text):
            b64 = base64.b64encode(raw_text.encode()).decode()
            new_filename = "text_file_{}_.txt".format(timestr)
            href = f'<a href="data:file/txt;base64,{b64}" download="{new_filename}"> Download text </a>'
            st.markdown(href, unsafe_allow_html=True)

        def progress_bar(duration):
            ctx = get_script_run_ctx()
            add_script_run_ctx(None, ctx)
            latest_iteration = st.empty()
            bar = st.progress(0)
            for i in range(duration + 1):
                latest_iteration.text(f'{duration - i} seconds left')
                # calculate percentage safely to prevent going over 100%
                percentage = min(int((100 / duration) * i), 100)
                bar.progress(percentage)
                time.sleep(1)
            st.text('Analyzing your speech...')

        r = sr.Recognizer()
        if st.button('Speak', help='Once you click, speak and wait for the transcription'):
            t = Thread(target=progress_bar, args=(duration,)) 
            add_script_run_ctx(t)
            t.start()
            try:
                with sr.Microphone() as source:
                    # read the audio data from the microphone
                    audio_data = r.record(source, duration=duration)
                    # convert speech to text
                    textFromSpeech = r.recognize_google(audio_data, language=language)
                    st.info(textFromSpeech)
                    if textFromSpeech:
                        text_downloader(textFromSpeech)
                        st.session_state.shared_text = textFromSpeech
                        st.success("Speech text saved to shared workspace text.")
            except Exception as e:
                st.error(f'Could not process audio: {e}')
if __name__ == "__main__":
    app()