# Tomato Leaf Disease Detection

This project is a machine learning-based system designed to classify and detect various diseases in tomato leaves using image recognition. It utilizes a Convolutional Neural Network (CNN) built with TensorFlow and Keras, and provides a user-friendly web interface powered by Streamlit for easy interaction.

## Project Structure

- **`main1.py`**: The Streamlit web application script. It provides a UI where users can upload an image of a tomato leaf, processes the image, and uses the trained model to predict the disease.
- **`training model`**: A Python script used for building, training, and evaluating the CNN model. It sets up data generators (with augmentation for the training set), defines the CNN architecture, trains the model, plots loss metrics, and saves the final model as `potatoes.keras`.
- **`Visualization`**: A Python script designed for loading the trained model and testing it on individual images. It uses OpenCV and Matplotlib to display the image along with its predicted disease and confidence level.
- **`Part 1.ipynb`**: A comprehensive Jupyter Notebook likely containing exploratory data analysis (EDA), detailed data preprocessing steps, and initial model training experiments.
- **`Part 2.ipynb`**: A Jupyter Notebook focused on model inference and evaluation. It demonstrates how to load the saved model and run predictions on test datasets, visualizing the output using Matplotlib.
- **`potatoes.keras`**: The saved pre-trained Keras model (Note: despite the name, it is trained to recognize tomato leaf diseases).

## Supported Classes

The model is trained to recognize the following 10 categories of tomato leaves:
1. Tomato - Bacterial Spot
2. Tomato - Early Blight
3. Tomato - Late Blight
4. Tomato - Leaf Mold
5. Tomato - Septoria Leaf Spot
6. Tomato - Spider Mites (Two-spotted spider mite)
7. Tomato - Target Spot
8. Tomato - Tomato Yellow Leaf Curl Virus
9. Tomato - Tomato Mosaic Virus
10. Tomato - Healthy

## Requirements

To run this project, you need the following Python libraries installed:
- TensorFlow
- Streamlit
- NumPy
- Pillow (PIL)
- Matplotlib
- OpenCV (`cv2`)

## How to Run the Web App

1. Ensure all dependencies are installed.
2. Open a terminal or command prompt in the project directory.
3. Run the following command to start the Streamlit server:
   ```bash
   streamlit run main1.py
   ```
4. Access the web app via the local URL provided in the terminal (usually `http://localhost:8501`).
5. Navigate to the "Disease Recognition" page using the sidebar and upload a tomato leaf image to get a prediction.

## Training a New Model

If you have the dataset available in `train` and `valid` directories:
1. Run the `training model` script to train a new model from scratch.
2. The script will automatically save the trained model as `potatoes.keras` in the current directory.
