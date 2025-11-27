import pandas as pd
def load_data():
    df = pd.read_csv("qa.csv")
    return df
data = load_data()
print("Data loaded succesfully")
print(data.head())
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
def build_model(data):
    vectorizer = TfidfVectorizer()
    question_vectors = vectorizer.fit_transform(data["question"])
    return vectorizer, question_vectors

vectorizer, question_vectors = build_model(data)
print("Model built successfully!")
def get_answer(user_question):
    user_vec = vectorizer.transform([user_question])
    similarity = cosine_similarity(user_vec, question_vectors)
    index = similarity.argmax()
    score = similarity[0][index]
    if score < 0.2:
        return "I am not sure about this. Please try asking in a different way."
    
    return data.iloc[index]["answer"]
print(get_answer("What is energy?"))
print(get_answer("Tell me about planets"))
print(get_answer("Who is Einstein?"))
def start_chat():
    print("Welcome to the Offline Science Chatbot!")
    print("Type 'exit' to stop.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Chatbot: Goodbye!")
            break

        response = get_answer(user_input)
        print("Chatbot:", response)
#start_chat()  #CLI Mode
# ---------------------------
# GUI Chatbot (Tkinter)
# ---------------------------
import tkinter as tk
from tkinter import scrolledtext

def start_gui():
    window = tk.Tk()
    window.title("Offline Science Chatbot")
    window.geometry("500x600")

    chat_area = scrolledtext.ScrolledText(window, wrap=tk.WORD, width=60, height=25)
    chat_area.pack(pady=10)
    chat_area.config(state='disabled')

    user_input = tk.Entry(window, width=50)
    user_input.pack(pady=10)

    def send_message():
        question = user_input.get()
        if not question.strip():
            return
        
        chat_area.config(state='normal')
        chat_area.insert(tk.END, "You: " + question + "\n")
        chat_area.config(state='disabled')

        answer = get_answer(question)
        
        chat_area.config(state='normal')
        chat_area.insert(tk.END, "Bot: " + answer + "\n\n")
        chat_area.config(state='disabled')

        chat_area.see(tk.END)
        user_input.delete(0, tk.END)

    send_button = tk.Button(window, text="Send", command=send_message)
    send_button.pack()

    window.mainloop()
start_gui()       # GUI mode