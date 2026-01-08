# from django.shortcuts import render

# # Create your views here.

from django.shortcuts import render
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

def default(request):
    return render(request, 'index.html')

def fake_profile_page(request):
    result = None
    
    if request.method == "POST":
        # Extract user inputs
        profile_pic = float(request.POST.get('profile pic', 0))
        username_length = float(request.POST.get('nums/length username', 0))
        fullname_words = float(request.POST.get('fullname words', 0))
        fullname_length = float(request.POST.get('nums/length fullname', 0))
        username = float(request.POST.get('name==username', 0))
        description_length = float(request.POST.get('description length', 0))
        external_URL = float(request.POST.get('external URL', 0))
        private = float(request.POST.get('private', 0))
        posts = float(request.POST.get('#posts', 0))
        followers = float(request.POST.get('#followers', 0))
        follows = float(request.POST.get('#follows', 0))

        # Load the trained model if it exists, otherwise train it
        model_path = 'instagram_model.h5'
        if os.path.exists(model_path):
            model = joblib.load(model_path)
        else:
            # Load the training data
            instagram_df = pd.read_csv('train.csv')
            X = instagram_df.drop(columns=['fake'])
            y = instagram_df['fake']

            # Split the data into training and testing sets
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            # Train the Random Forest model
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)

            # Save the trained model
            joblib.dump(model, model_path)

            y_pred = model.predict(X_test)
           
        # Prepare the input data
        input_data = [
            profile_pic,
            username_length,
            fullname_words,
            fullname_length,
            username,
            description_length,
            external_URL,
            private,
            posts,
            followers,
            follows
        ]
        
        # def predict_single_instance(input_data):
        #     # Check if input_data is numeric and of the right shape
        #     input_data = np.array(input_data).reshape(1, -1)
        #     prediction = model.predict(input_data)
        #     return 'Fake' if prediction[0] == 1 else 'Genuine'

        def predict_single_instance(input_data):
            feature_names = [
                "profile pic", "nums/length username", "fullname words", "nums/length fullname",
                "name==username", "description length", "external URL", "private",
                "#posts", "#followers", "#follows"
            ]
            input_df = pd.DataFrame([input_data], columns=feature_names)  # Convert to DataFrame
            prediction = model.predict(input_df)
            return 'Fake' if prediction[0] == 1 else 'Genuine'



        # Predict the result using numeric input data only
        result = predict_single_instance(input_data)

    return render(request, 'fake_profile_page.html', context={'result': result})