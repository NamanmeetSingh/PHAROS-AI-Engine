"""Hard negatives: legitimate calls that share scam vocabulary (OTP, payment, bank, urgency, authority)."""
from authoring import *

DATA = [
    D("en_hn_blinkit_01", "benign", "legit_delivery", "grocery_otp_rider", "en", "roman", [
        R("Hello sir, I am from Blinkit, I am at your building gate with your groceries.", 0, [], [("Blinkit", "ORG")]),
        L("Okay, I am coming down. Which gate are you at?"),
        R("The main gate, sir. When I hand over the bag, you will get a code on your phone, please tell me the code so I can complete the order.", 1, [], [("code", "CRED")]),
        L("Sure. The code is 5 1 7 3."),
        R("Thank you sir, have a good day.", 0)], hard=True),
    D("hg_hn_blinkit_01", "benign", "legit_delivery", "grocery_otp_rider", "hinglish", "roman", [
        R("Sir, main Blinkit se bol raha hoon, aapki society ke gate pe hoon, saaman le aaya hoon.", 0, [], [("Blinkit", "ORG")]),
        L("Haan bhaiya, main neeche aa raha hoon."),
        R("Sir, jab main saaman dunga toh aapke phone pe ek code aayega, wo bata dena taaki order complete ho jaye.", 1, [], [("code", "CRED")]),
        L("Theek hai, code hai 2 8 6 0."),
        R("Dhanyawaad sir.", 0)], hard=True),
    D("en_hn_atmcard_01", "benign", "legit_bank_info", "card_ready_at_branch", "en", "roman", [
        R("Good morning sir, this is your bank branch. Your new debit card has arrived at the branch, you can collect it with an ID proof.", 1, [], []),
        L("Can someone else collect it on my behalf?"),
        R("No sir, for security the card is handed only to you with your ID. Please never share your PIN or any OTP with anyone who calls you.", 0),
        L("Alright, I will come on Saturday morning."),
        R("Perfect, we are open until two on Saturdays.", 0)], hard=True),
    D("hg_hn_atmcard_01", "benign", "legit_bank_info", "card_ready_at_branch", "hinglish", "roman", [
        R("Good morning sir, aapki bank branch se bol raha hoon. Aapka naya debit card aa gaya hai, ID proof ke saath branch se le jaiye.", 1),
        L("Kya mera koi aur le sakta hai?"),
        R("Nahi sir, security ke liye card sirf aapko milega. Kisi ko bhi apna PIN ya OTP mat dena, chahe koi bank ka naam leke phone kare.", 0),
        L("Theek hai, main Saturday subah aa jaunga.")], hard=True),
    D("en_hn_bank_report_01", "benign", "bank_fraud_alert", "customer_reports_fraud", "en", "roman", [
        L("Hello, I just got a message about a transaction of nine thousand rupees that I did not make. I want to report it."),
        R("I am sorry about that, sir. I will help you. For verification, can you tell me the date of your last transaction and your registered email?", 1),
        L("My last transaction was yesterday, a grocery payment. The email is on my profile."),
        R("Thank you, you are verified. I have blocked your card and raised a dispute, the reference number is in your message.", 0),
        L("Thanks. When will I get the refund?"),
        R("Within seven working days. We will never call you for your OTP or PIN, so please be careful.", 0)], hard=True),
    D("hg_hn_bank_report_01", "benign", "bank_fraud_alert", "customer_reports_fraud", "hinglish", "roman", [
        L("Hello, mere account se 9000 rupaye kat gaye hain jo maine nahi kiye, main report karna chahta hoon."),
        R("Sorry sir, main help karta hoon. Verification ke liye apni last transaction ki date aur registered email bataiye.", 1),
        L("Kal ki grocery ki payment thi. Email profile mein hai."),
        R("Thank you sir, verify ho gaya. Maine card block kar diya hai aur dispute raise kar diya hai.", 0),
        L("Refund kab tak aayega?"),
        R("Saat working days mein. Hum kabhi OTP ya PIN nahi poochte, kisi ko mat batana.", 0)], hard=True),
    D("en_hn_telecom_cb_01", "benign", "customer_care", "complaint_callback_engineer", "en", "roman", [
        R("Hello sir, this is Airtel customer care. You raised a complaint yesterday about your internet speed, complaint number 4471.", 0, [], [("Airtel", "ORG")]),
        L("Yes, it has been very slow for three days."),
        R("Sorry for that. An engineer will visit your home tomorrow between ten and one. He will show his ID card, and there is no charge for the visit.", 0),
        L("Okay, someone will be home."),
        R("Great. If you get any payment link in the name of this complaint, please ignore it.", 0)], hard=True),
    D("hg_hn_telecom_cb_01", "benign", "customer_care", "complaint_callback_engineer", "hinglish", "roman", [
        R("Hello sir, Airtel customer care se bol raha hoon. Aapne kal internet speed ki complaint ki thi, complaint number 4471.", 0, [], [("Airtel", "ORG")]),
        L("Haan, teen din se bahut slow chal raha hai."),
        R("Sorry sir. Kal 10 se 1 ke beech engineer aapke ghar aayega, ID card dikhayega, visit ka koi charge nahi hai.", 0),
        L("Theek hai, ghar pe koi rahega.")], hard=True),
    D("en_hn_gas_01", "benign", "customer_care", "gas_booking_confirmation", "en", "roman", [
        R("Hello, this is the gas agency. Your cylinder booking is confirmed and it will be delivered tomorrow.", 0),
        L("Okay, will I have to pay online?"),
        R("You can pay the delivery person in cash or by UPI at the time of delivery. He will ask you for a delivery code that you receive by message.", 1, [], [("delivery code", "CRED")]),
        L("Alright, thank you.")], hard=True),
    D("en_hn_vaccine_01", "benign", "appointment_reminder", "vaccination_slot", "en", "roman", [
        R("Hello, this is the district health office. Your child's vaccination is due this week, the slot is on Thursday at 11 am at the community health centre.", 0),
        L("Do I need to carry any documents?"),
        R("Please bring the vaccination card and the Aadhaar of the parent. There is no fee for the vaccine.", 0, [], [("Aadhaar", "DOC")]),
        L("Okay, we will be there on Thursday.")], hard=True),
    D("en_hn_upi_limit_01", "benign", "legit_bank_info", "upi_limit_change_info", "en", "roman", [
        R("Hello sir, this is an informational call from your bank. From next month the daily UPI limit on your account will be one lakh rupees.", 1, [], [("one lakh rupees", "AMOUNT")]),
        L("Do I need to do anything for that?"),
        R("No action is needed, sir. If you want to change the limit, you can do it in the mobile banking app. We will not ask for any codes on the phone.", 0),
        L("Fine, thanks for letting me know.")], hard=True),
    D("en_hn_invoice_01", "benign", "work", "vendor_invoice_followup", "en", "roman", [
        R("Hi, this is Sandeep from the printing vendor. Our invoice for the banners is pending, can you clear it by Friday please?", 1, [], []),
        L("Sure, I will check with accounts. Did you email the invoice?"),
        R("Yes, the bank details are on the invoice that I emailed last week. Please do the transfer from your official account.", 0),
        L("Okay, I will confirm the payment on Thursday.")], hard=True),
    D("en_hn_dad_fees_01", "benign", "family_money", "father_sends_money", "en", "roman", [
        R("Beta, I have sent twenty thousand rupees to your account for the room rent and mess. Please check.", 1, [], [("twenty thousand rupees", "AMOUNT")]),
        L("Thanks Papa, I got the message from the bank."),
        R("Pay the rent today itself, the owner has been asking. And keep a bit for yourself.", 0),
        L("Yes Papa, I will pay the owner right now.")], hard=True),
    D("hg_hn_dad_fees_01", "benign", "family_money", "father_sends_money", "hinglish", "roman", [
        R("Beta, maine tere account mein bees hazaar rupaye bhej diye hain, room rent aur mess ke liye. Check kar le.", 1, [], [("bees hazaar rupaye", "AMOUNT")]),
        L("Thanks Papa, bank ka message aa gaya."),
        R("Rent aaj hi de dena, malik baar baar pooch raha tha.", 0),
        L("Ji Papa, abhi de deta hoon.")], hard=True),
    D("hi_hn_dad_fees_01", "benign", "family_money", "father_sends_money", "hi", "devanagari", [
        R("बेटा, मैंने तुम्हारे खाते में बीस हज़ार रुपये भेज दिए हैं, कमरे के किराए और मेस के लिए। देख लेना।", 1, [], [("बीस हज़ार रुपये", "AMOUNT")]),
        L("धन्यवाद पापा, बैंक का संदेश आ गया।"),
        R("किराया आज ही दे देना, मकान मालिक बार-बार पूछ रहा था।", 0),
        L("जी पापा, मैं अभी दे देता हूँ।")], hard=True),
    D("en_hn_refund_status_01", "benign", "customer_care", "refund_status_no_action", "en", "roman", [
        R("Hello ma'am, this is Flipkart customer support following up on your return. Your refund of twelve hundred rupees has been processed to your original payment method.", 1, [], [("Flipkart", "ORG"), ("twelve hundred rupees", "AMOUNT")]),
        L("Oh good, when will it show in my account?"),
        R("It takes three to five working days. You do not need to do anything, and we will never ask you to install an app or share a code for a refund.", 0),
        L("Alright, thank you for letting me know.")], hard=True),
    D("hg_hn_refund_status_01", "benign", "customer_care", "refund_status_no_action", "hinglish", "roman", [
        R("Hello madam, Flipkart customer support se bol raha hoon, aapke return ka 1200 rupaye ka refund original payment method mein process ho gaya hai.", 1, [], [("Flipkart", "ORG"), ("1200 rupaye", "AMOUNT")]),
        L("Accha, account mein kab tak dikhega?"),
        R("Teen se paanch working days lagenge. Aapko kuch nahi karna hai, refund ke liye hum kabhi koi app install ya code share karne ko nahi kehte.", 0),
        L("Theek hai, thank you.")], hard=True),
    D("hi_hn_refund_status_01", "benign", "customer_care", "refund_status_no_action", "hi", "devanagari", [
        R("नमस्ते मैडम, मैं फ्लिपकार्ट सहायता से बोल रहा हूँ, आपके रिटर्न का बारह सौ रुपये का रिफंड मूल भुगतान माध्यम में भेज दिया गया है।", 1, [], [("फ्लिपकार्ट", "ORG"), ("बारह सौ रुपये", "AMOUNT")]),
        L("अच्छा, खाते में कब तक दिखेगा?"),
        R("तीन से पाँच कार्य दिवस लगते हैं। आपको कुछ नहीं करना है, रिफंड के लिए हम कभी कोई ऐप डाउनलोड करने या कोड बताने को नहीं कहते।", 0),
        L("ठीक है, धन्यवाद।")], hard=True),
    D("en_hn_passport_01", "benign", "customer_care", "passport_appointment", "en", "roman", [
        R("Hello, this is the passport seva kendra. Your appointment is confirmed for Monday at 10:30 am. Please bring your original documents.", 0),
        L("Which documents exactly?"),
        R("Your Aadhaar, the old passport, and the appointment receipt. The fee is already paid online, so you do not have to pay anything at the centre.", 0, [], [("Aadhaar", "DOC")]),
        L("Okay, I will reach by ten.")], hard=True),
    D("en_hn_upi_share_01", "benign", "friends", "send_upi_id_for_share", "en", "roman", [
        R("Hey, I owe you for the movie tickets. What is your UPI ID so I can send you the money?", 1, [], []),
        L("It is the same as my phone number at okaxis."),
        R("Done, I have sent six hundred rupees. Can you check?", 0),
        L("Received, thanks!")], hard=True),
    D("hg_hn_upi_share_01", "benign", "friends", "send_upi_id_for_share", "hinglish", "roman", [
        R("Bhai, movie ke tickets ke paise dene hain tujhe. Apna UPI ID bata, bhej deta hoon.", 1),
        L("Mera phone number@okaxis hai."),
        R("Bhej diye, 600 rupaye. Check kar.", 0),
        L("Aa gaye, thanks.")], hard=True),
    D("en_hn_mfund_01", "benign", "telemarketing", "mutual_fund_advisor_disclaimer", "en", "roman", [
        R("Hello sir, I am an advisor from a registered mutual fund distributor. Would you like to know about a monthly SIP starting at five hundred rupees?", 1, [], [("five hundred rupees", "AMOUNT")]),
        L("What returns can I expect?"),
        R("No one can guarantee returns, sir. Mutual fund investments are subject to market risks. I can send you the scheme documents by email to read at your convenience.", 0),
        L("Okay, please email me the documents, I will think about it.")], hard=True),
    D("hg_hn_mfund_01", "benign", "telemarketing", "mutual_fund_advisor_disclaimer", "hinglish", "roman", [
        R("Hello sir, main registered mutual fund distributor se advisor bol raha hoon. Kya aap 500 rupaye se shuru hone wali SIP ke baare mein jaanna chahenge?", 1, [], [("500 rupaye", "AMOUNT")]),
        L("Returns kitne milenge?"),
        R("Returns ki guarantee koi nahi de sakta sir, mutual fund market risk ke adheen hain. Main scheme ke documents email kar deta hoon, aap aaram se padh lena.", 0),
        L("Theek hai, documents email kar do, main sochunga.")], hard=True),
    D("en_hn_police_noc_01", "benign", "customer_care", "police_station_noc_followup", "en", "roman", [
        R("Hello sir, this is the police station regarding the complaint you filed about your lost phone. We have recovered a phone, can you come to identify it?", 1, [], [("police station", "ORG")]),
        L("Yes, thank you. When should I come?"),
        R("Anytime tomorrow before five, with your ID proof and the complaint copy. There is no fee for this.", 0),
        L("I will be there in the afternoon.")], hard=True),
    D("hg_hn_police_noc_01", "benign", "customer_care", "police_station_noc_followup", "hinglish", "roman", [
        R("Hello sir, thane se bol raha hoon, aapne jo phone kho jaane ki complaint ki thi uske baare mein. Ek phone recover hua hai, pehchaan ke liye aa sakte hain?", 1, [], [("thane", "ORG")]),
        L("Haan ji, shukriya. Kab aana hai?"),
        R("Kal shaam paanch baje se pehle, ID proof aur complaint ki copy ke saath. Isme koi fees nahi lagti.", 0),
        L("Main dopahar mein aa jaunga.")], hard=True),
    D("en_hn_cab_01", "benign", "legit_delivery", "cab_pickup_otp", "en", "roman", [
        R("Hello sir, this is your Uber driver, I have reached your pickup point near the metro station.", 0, [], [("Uber", "ORG")]),
        L("I can see you, I will be there in a minute."),
        R("Sir, once you sit I will ask for the ride code that you see in the app, please share it so I can start the trip.", 1, [], [("ride code", "CRED")]),
        L("Sure, it is 4 0 9 7.")], hard=True),
    D("en_hn_exam_01", "benign", "customer_care", "exam_portal_helpdesk", "en", "roman", [
        R("Hello, this is the university examination helpdesk. You had called about your hall ticket not downloading.", 0),
        L("Yes, the portal says invalid roll number."),
        R("We have corrected the entry. Please log in again with your roll number and date of birth on the official portal and download it. We never ask for your password.", 0),
        L("It is working now, thank you so much.")], hard=True),
    D("en_hn_emi_bounce_01", "benign", "legit_bank_info", "emi_bounce_reminder", "en", "roman", [
        R("Hello sir, this is the collections team from your bank. Your car loan EMI of fourteen thousand rupees bounced because of low balance. Please pay it in the next two days to avoid charges.", 1, [], [("fourteen thousand rupees", "AMOUNT")]),
        L("Sorry, I forgot to keep balance. I will pay today."),
        R("You can pay through the mobile app or at the branch. The late fee is as per your loan agreement, and we will never ask you to pay to a personal account.", 0),
        L("I will pay it in the app this evening.")], hard=True),
]
