import streamlit as st

st.title("Capstone Team: A25-CS381")

person1, person2, person3 = st.columns(3, border=True)
with person1:
    st.header("Wahyu Damar Iswara")
    st.badge("Head Pose & Gaze Estimation and Web Development", color="green")
    st.text("Airlangga University")
    st.text("Robotics and AI Engineering")
    st.text("163231034")

with person2:
    st.header("Annisa Zalfa Putri Hascaryo")
    st.badge("Dataset and Object Detection", color="blue")
    st.text("Airlangga University")
    st.text("Robotics and AI Engineering")
    st.text("163231030")

with person3:
    st.header("Aryo Wahyu Nugroho")
    st.badge("Integration and Testing", color="violet")
    st.text("Airlangga University")
    st.text("Robotics and AI Engineering")
    st.text("163231017")