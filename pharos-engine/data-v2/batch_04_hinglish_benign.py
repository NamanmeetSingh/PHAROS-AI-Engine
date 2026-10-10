from authoring import *

DATA = [
    D("hg_b_swiggy_otp_01", "benign", "legit_delivery", "otp_to_rider", "hinglish", "roman", [
        R("Sir main Swiggy se bol raha hoon, aapke building ke gate pe khada hoon. Order le lijiye.", 0, [], [("Swiggy", "ORG")]),
        L("Haan bhaiya, 2 minute mein aata hoon."),
        R("Sir aapke phone pe ek OTP aaya hoga, wo bata dijiye taaki delivery complete ho jaye.", 1, [], [("OTP", "CRED")]),
        L("Haan aa gaya, 3 9 0 4."),
        R("Thank you sir, enjoy your meal.", 0)], hard=True),
    D("hg_b_cab_otp_01", "benign", "legit_delivery", "ola_cab_pickup_otp", "hinglish", "roman", [
        R("Hello sir, main Ola driver bol raha hoon. Main aapke pickup point pe pahunch gaya hoon, kaunsi gali mein khade ho?", 0),
        L("Main petrol pump ke saamne hoon, blue shirt mein."),
        R("Ha, dikh gaye. Sir gaadi mein baithte hi OTP bata dena, ride start karenge.", 1, [], [("OTP", "CRED")]),
        L("Theek hai, abhi aata hoon.")], hard=True),
    D("hg_b_bank_alert_01", "benign", "bank_fraud_alert", "txn_not_yours_card_blocked", "hinglish", "roman", [
        R("Sir, HDFC Bank ke fraud team se bol raha hoon. Aapke card pe ek 15,000 ka transaction hua hai Dubai mein. Kya aapne kiya?", 1, [], [("HDFC Bank", "ORG")]),
        L("Nahi, maine toh nahi kiya. Main India mein hi hoon."),
        R("Theek hai sir, maine card block kar diya hai. Aapko nayi card 5 din mein mil jayegi. Hum kabhi OTP ya PIN nahi poochte, kisi ko bhi mat batana.", 0),
        L("Accha, dhanyawaad bataane ke liye.")], hard=True),
    D("hg_b_family_money_01", "benign", "family_money", "udhaar_for_emi", "hinglish", "roman", [
        R("Bhai, ek help chahiye. Bike ki EMI bharni hai, 6000 rupaye udhaar de sakta hai kya? Salary aate hi lauta dunga.", 1, [], [("6000 rupaye", "AMOUNT")]),
        L("Haan yaar, kisi baat ki tension nahi, abhi bhej raha hoon."),
        R("Thanks bhai, tu best hai. Mil gaye paise.", 0),
        L("Koi baat nahi, tension mat lena.")], hard=True),
    D("hg_b_family_02", "benign", "family_money", "mummy_gas_booking", "hinglish", "roman", [
        R("Beta, gas cylinder book karna hai, mujhe app mein nahi dikhta. Tu kar dega?", 0),
        L("Haan Mummy, abhi kar deta hoon. Payment bhi main kar dunga."),
        R("Accha theek hai. Delivery waale ko OTP chahiye hoga, wo mere phone pe aayega, main bata dungi.", 0, [], [("OTP", "CRED")]),
        L("Haan perfect, koi dikkat ho toh mujhe call karna.")], hard=True),
    D("hg_b_doctor_01", "benign", "appointment_reminder", "doctor_visit", "hinglish", "roman", [
        R("Hello sir, main Dr Mehra ke clinic se bol rahi hoon. Kal shaam 6 baje aapka appointment hai, confirm karna tha.", 0, [], [("Dr Mehra", "ORG")]),
        L("Haan confirm hai, par thoda late aaunga, kya 6:30 chalega?"),
        R("Haan sir 6:30 bhi chalega. Please apne purane reports le aana.", 0),
        L("Theek hai, shukriya.")]),
    D("hg_b_telemkt_01", "benign", "telemarketing", "credit_card_offer_declined", "hinglish", "roman", [
        R("Hello sir, main ICICI Bank se baat kar rahi hoon. Aapke liye ek lifetime free credit card ka offer hai.", 1, [], [("ICICI Bank", "ORG")]),
        L("Mujhe credit card nahi chahiye, mujhe dobara call mat karna."),
        R("Koi baat nahi sir, main aapka number DND mein daal deti hoon. Aapka din shubh ho.", 0),
        L("Thank you, bye.")]),
    D("hg_b_work_01", "benign", "work", "meeting_reschedule", "hinglish", "roman", [
        R("Hi, kal ki meeting 11 se 2 baje shift kar sakte hain? Client ko thoda late hoga.", 0),
        L("Haan chalega, mujhe koi dikkat nahi hai. Calendar invite update kar do."),
        R("Done, abhi bhej deta hoon. Aur presentation ka final version kab tak aa jayega?", 0),
        L("Aaj raat tak mail kar dunga.")]),
    D("hg_b_friends_01", "benign", "friends", "trip_plan", "hinglish", "roman", [
        R("Bhai, is weekend Kasauli chalte hain, sab ready hain. Tu aa raha hai na?", 0),
        L("Haan yaar, kitne baje nikalna hai?"),
        R("Subah 6 baje, meri gaadi mein sab aa jayenge. Petrol ka kharcha sab share kar lenge.", 0),
        L("Done, main sharp 6 baje tere ghar pahunch jaunga.")]),
    D("hg_b_landlord_01", "benign", "family_money", "landlord_rent", "hinglish", "roman", [
        R("Sir, Sharma ji bol raha hoon, ghar ke malik. Is mahine ka kiraya abhi tak nahi aaya, bhej dijiye.", 1, [], [("kiraya", "AMOUNT")]),
        L("Maaf kijiye uncle, main aaj shaam tak UPI se bhej deta hoon."),
        R("Theek hai beta, Google Pay pe bhej dena. Wahi number hai jo pichhli baar tha.", 0),
        L("Ji uncle, bhej diya jayega.")], hard=True),
    D("hg_b_school_01", "benign", "customer_care", "school_ptm", "hinglish", "roman", [
        R("Namaste, main DPS school se bol rahi hoon. Is Saturday PTM hai, aap aa sakenge?", 0, [], [("DPS", "ORG")]),
        L("Haan ji, kitne baje hai?"),
        R("Subah 10 se 12. Class teacher se milna zaroori hai, fees ke baare mein bhi baat hogi, par payment school ke portal pe hi karni hai.", 0),
        L("Theek hai, main aa jaunga.")], hard=True),
    D("hg_b_electric_01", "benign", "customer_care", "bijli_complaint_followup", "hinglish", "roman", [
        R("Sir, bijli board se call hai. Aapne jo complaint ki thi voltage ki, uske liye humare lineman kal subah aayenge.", 0, [], [("bijli board", "ORG")]),
        L("Accha, kitne baje tak?"),
        R("10 se 12 ke beech. Aapko kuch pay nahi karna hai, ye free service hai.", 0),
        L("Theek hai, dhanyawaad.")]),
]
