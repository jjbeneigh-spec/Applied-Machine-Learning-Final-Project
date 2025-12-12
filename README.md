# CSCI349 Final Project

## Author: Jack Beneigh


## Link to Video

Link: https://drive.google.com/file/d/17kqf88i7jfVq3oW1osr1SpiEZNpfCKD5/view?usp=drive_link


## Packages and Data Link

Keras, Pandas, Numpy, Seaborn, matplotlib, Tensorflow, Tranformers, Torch, AST

Link: https://www.kaggle.com/datasets/fahadrehman07/movie-reviews-and-emotion-dataset


## Description
The problem that I will be worling on for this final project is a movie rating classifier. The dataset that I will be working with is from Kaggle and has over 46K observations. This medium sized dataset has seven different variables in different types including text and numerical values. The goal of this project is to try and build a hybrid model; using a text tokenization model for my textual data and also a Keras neural network for my numerical and one-hot encoded data. This project will help me dive deeper into the Keras library and also try and explore a new subject with transformer models.

## Model Description

The model is a Fusion architecture that combines unstructured text data with structured metadata to predict movie ratings. It consists of three main input streams:

Text Features (Reviews): Features extracted using a pre-trained DistilBERT model (distilbert-base-uncased) with a maximum sequence length of 256.

Text Features (Descriptions): Features extracted using DistilBERT with a maximum sequence length of 128.

Structured Data: A combination of:

    Movie Name Embeddings: A learned embedding layer for the 1,583 unique movie names.

    Metadata Features: A dense layer processing 28 structured features, including one-hot encoded Genres and Emotions.

## Discussion

The most significant challenge in this project was managing the computational complexity introduced by the unstructured text data. Unlike standard datasets, the movie reviews and descriptions required heavy preprocessing, initially leading to a "CPU bottleneck" where a single training epoch took over 100 minutes. This led to myself having to constantly review my model's architecture. This surprise forced a pivot from a standard end-to-end fine-tuning approach to a Two-Step Feature Extraction pipeline. This significantly helped my CPU bottleneck by treating the DistilBERT model as a fixed feature extractor rather than a trainable layer. While I evaluated four different BERT variants, distilbert-base-uncased was ultimately selected for its optimal balance of speed and performance, proving that a smaller model could still run well for this task without the resource overhead of larger transformers. I was able to cache the 768-dimensional embeddings which in turn reduced the training time to seconds. Because of this I was able to train and test my keras model in minutes which led to more time that I could spend on hyper-parameter tuning. 

Regarding feature importance, the model’s performance metrics reveal a clear hierarchy in predictive power. The "Review" and "Description" towers were evidently the most useful features, driving high F1-scores (0.80+) for the clearly polarized "Positive" and "Negative" classes. In contrast, the structured features (such as genres and emotions) appeared less predictive than anticipated. This is highlighted by the model's struggle with the "Medium" class (F1-score of 0.58). The inability of the model to effectively distinguish "average" movies suggests that a movie's quality is far more dependent on the specific sentiment expressed in the text than on its genre or year. Certain reviews that main have some positive text and also negative would confuse the model. Because of this the medium class had the lowest predictive scores. If I were to continue this project further, I would focus on unfreezing the BERT layers to allow the model to learn specific linguistic patterns for "Medium" reviews, rather than relying more heavily on the structured input and also maybe invest in a better computer!

## Conclusion

In conclusion, this project successfully demonstrated the power of a Multi-Input Fusion Network to predict movie ratings by combining different data types. By architecting a three-tower model that combines deep semantic text representations from DistilBERT with structured data, I achieved a validation accuracy of approximately 75.2%. The project went beyond simple classification, requiring a greater engineering of a fusion pipeline to overcome my hardware limitation. I was able in the end to create a highly efficient workflow that effectively handled over 46,000 observations.

The 75% accuracy benchmark serves as a strong baseline, but the discrepancy between class performance suggests that future work should prioritize fine-tuning the transformer layers. Overall, the project highlights the trade-offs between computational efficiency and model complexity. This project made me much more aware of the computational power neeede for even some small neural networks and transformers. It was a good starter project to explore these techniques and I hope to continue this type of work soon.