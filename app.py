import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title=" 📦Product Return Prediction System", page_icon="🎁", layout="centered")        
st.title("📦 Product Return Prediction System"  )
st.caption("Machine Learning Model to Predict Product Returns")
st.divider()

df = pd.read_csv("Product.csv")
x = df[[ "Product_Price", "Delivery_Days", "Customer_Rating", "Purchase_Count" ]]   
y = df["Return_Status"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42,stratify=y)
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(x_train, y_train)
prediction = model.predict(x_test)
accuracy = accuracy_score(y_test, prediction)
#dashboard design
col1,col2 , col3 = st.columns(3)
with col1:
    st.metric("Accuracy", f"{accuracy:.2f}")
with col2:
    st.metric("Total Records", len(df))
with col3:  
    st.metric("Features",x.shape[1])
st.divider()

tab1 ,tab2 ,tab3 = st.tabs(["📊 Dataset", "📈 Statistics", "❓ Missing value"])
with tab1:
    st.dataframe(df,use_container_width=True)
with tab2:
    st.write(df.describe())
with tab3:
    st.write(df.isnull().sum())
st.divider()


st.subheader("Enter product Details")
left,right = st.columns(2)
with left:
    price = st.number_input("Predict  Price", min_value=500, step=100,max_value=10000,value=2500)
    rating = st.slider("Customer Rating", 1,5,4)
with right:
    days = st.slider("🚛 Delivery Days", 1,10,5)
    purchase = st.slider("🛒🛒🛒 Purchase Count",min_value=1, max_value=20, value=5,step=1)

st.divider()
if st.button("🤔 Product Return Status",use_container_width=True):
    result = model.predict([[price, days, rating, purchase]])
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Prediction Result")
        if result[0] == 1:
            st.error("❌ Product will be returned")
            st.warning("⚠️ Please check the product details and delivery days to reduce the chances of return")
        else:
            st.success("✅ Product will not be returned")
            st.info("ℹ️ Please ensure the product quality and delivery time to maintain customer satisfaction")  

    with col2:
        st.subheader("Enter Product Details")
        st.write(f"**Product Price:**🪙{price}")     
        st.write(f"**Delivery Days:**🚛{days}")
        st.write(f"**Customer Rating:**⭐{rating}")
        st.write(f"**Purchase Count:**🛒{purchase}")

st.divider()
csv = df.to_csv(index=False)
st.download_button("📥 Download Dataset", csv, "Product.csv", "text/csv", key='download-csv',use_container_width=True)     

with st.expander("ℹ️ About this App"):
    st.write(
        """
     ###Project Return Prediction
     This project whether customers will return the product or not based on the product price, delivery days, customer rating and purchase count. The model is trained using Decision Tree Classifier algorithm and has an accuracy of 0.85. The dataset used for training the model is also available for download.
      ***Algorithm Used:*** Decision Tree Classifier
      **Input Features:**
      - Product Price
      - Delivery Days
      - Customer Rating
      - Purchase Count  

      ***Output***
        -  Product will be returned 
        - Product will not be returned
        """
    )
st.divider()
st.caption("Developed by: [Kaushal soni] | [kaushalsonij@gmail.com] | [https://www.linkedin.com/in/kaushal-soni-b33884416/] | [https://github.com/kaushalsonij-ops/product]")    
