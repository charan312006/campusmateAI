
import streamlit as st
from streamlit_firebase_auth import FirebaseAuth
import firebase_admin
from firebase_admin import credentials, firestore


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CampusMate AI",
    page_icon="🎓",
    layout="centered"
)


# =========================================================
# FIREBASE WEB CONFIGURATION
# =========================================================

firebase_config = {
    "apiKey": st.secrets["firebase"]["apiKey"],
    "authDomain": st.secrets["firebase"]["authDomain"],
    "projectId": st.secrets["firebase"]["projectId"],
    "storageBucket": st.secrets["firebase"]["storageBucket"],
    "messagingSenderId": st.secrets["firebase"]["messagingSenderId"],
    "appId": st.secrets["firebase"]["appId"],
}


# =========================================================
# FIREBASE ADMIN / FIRESTORE
# =========================================================

# =========================================================
# FIREBASE ADMIN / FIRESTORE
# =========================================================

def initialize_firestore():

    service_account_path = (
        "firebase-service-account.json"
    )

    if not firebase_admin._apps:

        cred = credentials.Certificate(service_account_path)

        firebase_admin.initialize_app(cred)

    return firestore.client()


try:

    db = initialize_firestore()

except Exception as e:

    st.error("Firebase Firestore connection failed.")

    st.code(str(e))

    st.stop()

# =========================================================
# FIREBASE AUTHENTICATION
# =========================================================

auth = FirebaseAuth(firebase_config)

user = auth.check_session()


# =========================================================
# CAMPUSMATE AI LOGIN
# =========================================================

st.title("🎓 CampusMate AI")

st.subheader("Your intelligent college assistant")


if user:

    st.success("Login successful!")

    name = user.get("displayName") or "Student"

    email = user.get("email", "")

    # Firebase Authentication user ID
    user_id = user.get("localId") or user.get("uid")

    st.write(f"Welcome, {name}")

    st.write(f"Email: {email}")

    st.divider()

    # =====================================================
    # SAVE USER TO FIRESTORE
    # =====================================================

    if user_id:

        try:

            db.collection("users").document(user_id).set(
                {
                    "name": name,
                    "email": email,
                    "last_login": firestore.SERVER_TIMESTAMP,
                },
                merge=True
            )

            st.success("User data saved to Firestore!")

        except Exception as e:

            st.error("Could not save user data.")

            st.code(str(e))

    else:

        st.warning("Firebase user ID was not found.")

    st.write("You are logged in successfully.")

    auth.logout_form()


else:

    st.info("Please log in to continue.")

    result = auth.login_form()

    if result:

        st.rerun()