# Student Performance Predictor

This project is a Student Performance Predictor built using a Bayesian Network. It infers the probability of a student's performance category (Low, Medium, or High) based on factors such as hours studied, previous scores, sleep hours, and participation in extracurricular activities.

## Project Structure

- `data/Student_Performance.csv`: The dataset used to train the Bayesian network.
- `train_model.py`: Reads the data, preprocesses it, defines the structure of a `DiscreteBayesianNetwork` using `pgmpy`, fits the model using `MaximumLikelihoodEstimator`, and saves the trained model to the `models/` directory.
- `app.py`: A Streamlit web application that provides a user-friendly interface to input student details and displays the performance probability using Variable Elimination inference.
- `requirements.txt`: Contains all the necessary Python libraries required to run this project.
- `models/`: Directory where the trained model (`bayesian_model.pkl`) is stored.

## Technologies Used

- **pgmpy**: For defining and making inferences using the Discrete Bayesian Network.
- **Streamlit**: To build the interactive frontend UI.
- **Pandas**: For data manipulation and preprocessing.
- **Joblib**: For saving and loading the trained model.

## Setup and Execution

Follow these instructions to run the project locally.

### 1. Prerequisites
Make sure you have Python installed. It is recommended to use a virtual environment.

### 2. Install Dependencies
Open your terminal in the project's root directory and run the following command to install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Train the Model
Before running the web app, you need to train the model so that the `bayesian_model.pkl` is generated. Run the following command:

```bash
python train_model.py
```
This will read the data from `data/Student_Performance.csv`, train the Discrete Bayesian Network, and save the binary model file in the `models/` folder.

### 4. Run the Application
Once the model is trained and saved, you can launch the Streamlit web application.

```bash
streamlit run app.py
```
This will start a local web server and automatically open the application in your default web browser. Enter the various student factors to predict their performance!
