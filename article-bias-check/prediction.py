# @title
# You will need to install sentence-transformers:
# !pip install sentence-transformers pandas scikit-learn

import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sentence_transformers import SentenceTransformer

class PoliticalBiasAnalyzerLightweight:
    def _init_(self, data_path='news_dataset_expanded.tsv', model_name='all-MiniLM-L6-v2'):
        self.data_path = data_path
        self.embedding_model = SentenceTransformer(model_name)
        self.classifier = None
        self._train()

    def _load_and_prepare_data(self):
        """Loads the TSV dataset."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"{self.data_path} not found.")

        df = pd.read_csv(self.data_path, sep='\t')
        df.dropna(subset=['content', 'bias'], inplace=True)
        print(f"Loaded {len(df)} articles from {self.data_path}")
        return df

    def _train(self):
        """Generates embeddings and trains a lightweight classifier."""
        df = self._load_and_prepare_data()

        print("\nGenerating sentence embeddings for the dataset...")
        # This part takes time once, as it processes all articles.
        # The model reads the text and converts each article into a 384-dimension vector.
        embeddings = self.embedding_model.encode(df['content'].tolist(), show_progress_bar=True)
        print("Embeddings generated.")

        X = np.array(embeddings)
        y = df['bias']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

        # We can use a simple, fast classifier now.
        # LogisticRegression is a great choice for this.
        classifier = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)

        print("\nTraining the classifier on embeddings...")
        classifier.fit(X_train, y_train)
        print("Classifier training completed.")
        self.classifier = classifier

        print("\n--- Model Performance on Test Set ---")
        y_pred = self.classifier.predict(X_test)
        print(classification_report(y_test, y_pred))

    def predict(self, text):
        """Predicts the bias of a new text by first creating its embedding."""
        # Convert the new text into a numerical embedding
        embedding = self.embedding_model.encode([text])
        
        # Use the lightweight classifier to predict on the embedding
        prediction = self.classifier.predict(embedding)[0]
        
        # Get the probability scores for the prediction
        probabilities = self.classifier.predict_proba(embedding)[0]
        confidence = max(probabilities)

        return {
            'prediction': prediction,
            'confidence': float(confidence)
        }

# --- Main execution ---
if __name__ == "_main_":
    try:
        # This will take some time to download the embedding model the first time.
        # The embedding generation is the most time-consuming part.
        analyzer = PoliticalBiasAnalyzerLightweight()

        # Test with the polarizing statement that the SVM model failed on
        polarizing_text = "Defund the police. All drugs should be decriminalized and the police should work with mental health workers. Instead of throwing these addicts in jail or murdering then on the streets, we should be helping them get back on track."
        result = analyzer.predict(polarizing_text)

        print("\n--- Sample Prediction ---")
        print(f"Text: '{polarizing_text[:100]}...'")
        print(f"Prediction: {result.get('prediction', 'N/A').upper()}")
        print(f"Confidence: {result.get('confidence', 0):.1%}")

    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")