from multiapp import Multiapp
from pages import (
    home,
    text,
    speech,
    emotionClassifier,
    workspace,
    model_evaluation,
    guided_pipeline,
    insights,
    journal,
)

app = Multiapp()

app.add_app("Unified Workspace (Recommended)", workspace.app)
app.add_app("Guided Pipeline (One-Click)", guided_pipeline.app)
app.add_app("📓 Emotion Journal", journal.app)
app.add_app("Emotion Insights Lab", insights.app)
app.add_app("Home", home.app)
app.add_app("Emotion Text Classifier", emotionClassifier.app)
app.add_app("Speech to text", speech.app)
app.add_app("Translation (In progress)", text.app)
app.add_app("Model evaluation & metrics", model_evaluation.app)

app.run()

