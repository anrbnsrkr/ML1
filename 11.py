import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model


class MLModel():
    def __init__(self) -> None:
        pass
    
    def train(self, X, y):
        NotImplemented
    
    def predict(self, X):
        NotImplemented
    
    
class TextSeqModel(MLModel):
    def __init__(self) -> None:
        self.model = load_model('models/text_model.h5')

    def predict(self, X):# random predictions
        X = self.preprocess(X)
        probabilities = self.model.predict(X)
        
        # Convert probabilities to binary values (0 or 1) using a threshold of 0.5
        binary_predictions = (probabilities >= 0.5).astype(int)
        return binary_predictions.flatten()

    def preprocess(self, X):
        # Initialize the shape for one-hot encoding
        sequence_length = len(X[0])
        one_hot_matrix = np.zeros((len(X), sequence_length, 10), dtype=np.int8)
        
        # One-hot encode the input sequences
        for seq_index, sequence in enumerate(X):
            for char_index, char in enumerate(sequence):
                one_hot_matrix[seq_index][char_index][int(char)] = 1
                
        return one_hot_matrix
    
    
class EmoticonModel(MLModel):
    def __init__(self) -> None:
        self.model = load_model('models/emoticon_model.h5')
        self.bits = 8

    def predict(self, X):
        X = self.preprocess(X)

        # Get predicted probabilities from the Keras model
        probabilities = self.model.predict(X)
        
        # Convert probabilities to binary values (0 or 1) using a threshold of 0.5
        binary_predictions = (probabilities >= 0.5).astype(int)
        return binary_predictions.flatten()

    def preprocess(self, X):
        """
        Converts each emoticon string in the dataset to a binary representation.

        Parameters:
        X (list of str): A list of emoticon strings.

        Returns:
        np.ndarray: A 3D numpy array where each character in the emoticon string is 
                    represented as an 8-bit binary vector. The shape is (num_samples, max_length, bits).
        """
        max_length = 13  # Maximum number of characters per emoticon string
        num_samples = len(X)

        # Initialize a 3D array to store binary-encoded representations of emoticons
        binary_emoticon_matrix = np.zeros((num_samples, max_length, self.bits), dtype=np.int8)

        # Iterate through each emoticon string
        for sample_idx, emoticon in enumerate(X):
            # Process each character in the emoticon up to 'max_length'
            for char_idx, character in enumerate(emoticon[:max_length]):
                # Get the ASCII value of the character
                ascii_value = ord(character)

                # Convert the ASCII value to binary and store it in the array
                for bit_position in range(self.bits):
                    binary_emoticon_matrix[sample_idx, char_idx, bit_position] = ascii_value % 2
                    ascii_value //= 2

        return binary_emoticon_matrix
    

class FeatureModel(MLModel):
    def __init__(self) -> None:
        self.model = load_model('models/feature_model.h5')

    def predict(self, X): 
        probabilities = self.model.predict(X)
        
        # Convert probabilities to binary values (0 or 1) using a threshold of 0.5
        binary_predictions = (probabilities >= 0.5).astype(int)
        return binary_predictions.flatten()
    
    
class CombinedModel(MLModel):
    def __init__(self, feature_model, emoticon_model, text_model) -> None:
        self.feature_model = feature_model
        self.emoticon_model = emoticon_model
        self.text_model = text_model
        self.deep_features_extractor = load_model('features_extractor/deep_features_extractor.keras')
        self.emoticon_features_extractor = load_model('features_extractor/emoticon_features_extractor.keras')  
        self.text_sequence_features_extractor = load_model('features_extractor/text_sequence_features_extractor.keras')
        self.model = joblib.load('models/combined_model.pkl')

    def predict(self, X1, X2, X3):
        X = self._concatenate_features(X1, X2, X3)
        binary_predictions = self.model.predict(X)
        return binary_predictions.flatten()

    def _extract_features(self, X1, X2, X3):
        """
        Extracts features from the input data using the respective feature extractors.

        Parameters:
        X1 (np.ndarray): Input data for feature extraction.
        X2 (list of str): Input emoticon strings for feature extraction.
        X3 (list of str): Input text sequences for feature extraction.

        Returns:
        tuple: Extracted features from the three feature extractors.
        """
        # Extract deep features
        deep_features = self.deep_features_extractor.predict(X1)

        # Extract emoticon features
        emoticon_features = self.emoticon_features_extractor.predict(self.emoticon_model.preprocess(X2))

        # Extract text sequence features
        text_sequence_features = self.text_sequence_features_extractor.predict(self.text_model.preprocess(X3))

        return deep_features, emoticon_features, text_sequence_features

    def _concatenate_features(self, X1, X2, X3):
        # Concatenate the features along the second axis
        X1, X2, X3 = self._extract_features(X1, X2, X3)
        concatenated_features = np.concatenate((X1, X2, X3), axis=1)
        return concatenated_features
    
    
def save_predictions_to_file(predictions, filename):
    with open(filename, 'w') as f:
        for pred in predictions:
            f.write(f"{pred}\n")


if __name__ == '__main__':
    # read datasets
    test_feat_X = np.load("datasets/test/test_feature.npz", allow_pickle=True)['features']
    test_emoticon_X = pd.read_csv("datasets/test/test_emoticon.csv")['input_emoticon'].tolist()
    test_seq_X = pd.read_csv("datasets/test/test_text_seq.csv")['input_str'].tolist()
    
    # your trained models 
    feature_model = FeatureModel()
    text_model = TextSeqModel()
    emoticon_model  = EmoticonModel()
    best_model = CombinedModel(feature_model, emoticon_model, text_model)
    
    # predictions from your trained models
    pred_feat = feature_model.predict(test_feat_X)
    pred_emoticons = emoticon_model.predict(test_emoticon_X)
    pred_text = text_model.predict(test_seq_X)
    pred_combined = best_model.predict(test_feat_X, test_emoticon_X, test_seq_X)
    
    # saving prediction to text files
    save_predictions_to_file(pred_feat, "pred_feat.txt")
    save_predictions_to_file(pred_emoticons, "pred_emoticon.txt")
    save_predictions_to_file(pred_text, "pred_text.txt")
    save_predictions_to_file(pred_combined, "pred_combined.txt")
    
    
