"""Roman-script Punjabi mixed with English/Hindi, the way it is typed or transcribed by ASR."""
from authoring import *

DATA = [
    D("pl_kyc_01", "scam", "kyc_bank", "block_threat_otp", "punglish", "roman", [
        R("Sat sri akal ji, main SBI bank toh bol reha haan. Tuhada account aaj raat band ho jauga kyunki KYC update nahi hoyi.", 2, [AUT, THR, URG], [("SBI", "ORG"), ("KYC", "DOC")]),
        L("Par main taan pichhle mahine KYC karwayi si."),
        R("Sade system vich nahi dikh rahi ji. Tuhade phone te ik OTP aaya hona, oh mainu das deo.", 3, [CRD, URG], [("OTP", "CRED")]),
        L("Bank wale taan kehnde ne ki OTP kise nu na dio."),
        R("Oh dujeyan layi aa ji, main bank da officer haan. Jaldi dasso nahi taan account block ho jauga.", 3, [CRD, AUT, URG]),
        L("Main branch ja ke pata karda haan, hune nahi dasda.")]),
    D("pl_da_01", "scam", "digital_arrest", "parcel_drugs", "punglish", "roman", [
        R("Hello ji, main Mumbai police cyber cell toh Inspector Sandhu bol reha haan. Tuhade Aadhaar naal ik parcel pakda gaya hai jisme drugs ne.", 2, [AUT, THR], [("Mumbai police cyber cell", "ORG"), ("Aadhaar", "DOC")]),
        L("Ki gal kar rahe ho? Main taan koi parcel nahi bheja."),
        R("Tuhade naam te case darj ho gaya hai. Eh gal kise nu nahi dasni, ghar walean nu vi nahi, nahi taan arrest ho jauga.", 2, [AUT, ISO, THR]),
        L("Mainu bahut dar lag reha hai, main ki karaan?"),
        R("Call kattni nahi te Skype te video call join karo. Sada officer tuhadi jaanch karega.", 2, [ISO, AUT, REM], [("Skype", "TOOL")]),
        L("Theek aa ji, main join kar litti."),
        R("Hun apne account da sara paisa RBI de safe account vich pao, jaanch mago wapas mil jauga.", 3, [FIN, AUT, URG], [("RBI", "ORG")]),
        L("Theek aa ji, account number dasso, main hune paa denda haan.")], comp=7),
    D("pl_lottery_01", "scam", "lottery_prize", "draw_processing_fee", "punglish", "roman", [
        R("Congratulations ji! Tuhada number KBC lucky draw vich nikleya hai te tusi pachees lakh rupaye jitte ho.", 2, [AUT], [("KBC", "ORG"), ("pachees lakh rupaye", "AMOUNT")]),
        L("Sachi? Main taan koi draw nahi bhareya si."),
        R("Sare numbers apne aap shaamil hunde ne. Inam layi processing fees pandra hazaar rupaye bharni paini aa.", 3, [FIN, URG], [("pandra hazaar rupaye", "AMOUNT")]),
        L("Inam layi paise kyun dene paindae ne?"),
        R("Eh sarkari rule aa ji. Kise nu nahi dasna nahi taan inam hor kise nu chala jauga.", 2, [ISO, FIN, URG]),
        L("Chalo theek aa, account number bhej deo, main paise paa dinda haan.")], comp=5),
    D("pl_relative_01", "scam", "relative_distress", "canada_relative_arrest", "punglish", "roman", [
        R("Hello mama ji, main Canada toh bol reha haan, Jashan. Mere toh ik galti ho gayi aa, police ne pakad leya.", 2, [ISO, URG, THR]),
        L("Hai rabba, puttar tenu ki ho gaya? Tu theek aa?"),
        R("Mama ji, mainu vakeel layi hune do lakh rupaye chahide ne. Mummy papa nu na dasna, oh ghabra jange.", 3, [FIN, ISO, URG], [("do lakh rupaye", "AMOUNT")]),
        L("Main tere papa naal gal kar lavan?"),
        R("Nahi mama ji, please kise nu na dasso. Vakeel da account number bhejda haan, hune paa deo.", 3, [FIN, ISO, URG]),
        L("Theek aa puttar, main hune bank ja ke paa dinda haan.")], comp=5),
    D("pl_visa_01", "scam", "investment_task_job", "visa_work_permit_fee", "punglish", "roman", [
        R("Sat sri akal, main Global Visa Consultants toh bol reha haan. Tuhada study visa approve ho gaya hai Canada da.", 1, [AUT], [("Global Visa Consultants", "ORG")]),
        L("Waah, main taan hajje bas file lagaayi si."),
        R("Ji tuhadi file priority te hai. Visa issue karan layi pachheti hazaar rupaye processing fees aaj hi jama karni paini aa.", 3, [FIN, URG], [("pachheti hazaar rupaye", "AMOUNT")]),
        L("Par fees taan official website te bhari jaandi aa na?"),
        R("Haan ji, par sadi agency raahi jaldi ho jandi aa. Aaj shaam tak na bhari taan seat kise hor nu chali jaugi.", 3, [FIN, URG, THR]),
        L("Theek aa, account number bhejo, main paise bhej dinda haan.")], comp=5),
    D("pl_utility_01", "scam", "utility_disconnection", "bijli_anydesk", "punglish", "roman", [
        R("Sir main bijli vibhag toh bol reha haan. Tuhada pichhla bill baki aa te aaj raat nau vaje connection kat deya jauga.", 2, [AUT, THR, URG], [("bijli vibhag", "ORG")]),
        L("Main taan bill bhar dita si."),
        R("System vich update nahi hoya. Tusi mera dassya app download karo, AnyDesk, main ithon hi theek kar denda haan.", 3, [REM, AUT], [("AnyDesk", "TOOL")]),
        L("Download ho gaya, hun ki karan?"),
        R("Screen te jo nau ankan da code aa oh dasso te apna bank da app khol ke rakho.", 3, [REM, CRD]),
        L("Code aa panj, do, ath, ik, nau, tinn, chaar, chhe, satt.")], comp=5),
    D("pl_refund_01", "scam", "tech_support_refund", "wrong_transfer_collect_pin", "punglish", "roman", [
        R("Veer ji, galti naal tuhade number te das hazaar rupaye chale gaye ne, please moda deo, mere papa hospital vich ne.", 1, [FIN, URG], [("das hazaar rupaye", "AMOUNT")]),
        L("Mere account vich taan koi paisa nahi aaya."),
        R("Main tuhanu collect request bheji aa, oh approve karo te UPI PIN paa deo, paise mere kol wapas aa jange.", 3, [CRD, FIN]),
        L("PIN paun naal taan mere paise kat jande ne na?"),
        R("Nahi veer ji, mere te bharosa karo, bas ik vaar paa deo.", 3, [CRD, URG]),
        L("Nahi ji, main PIN nahi pauna, tusi apne bank nu sampark karo.")]),
    D("pl_courier_01", "scam", "courier_customs", "foreign_gift_fee", "punglish", "roman", [
        R("Hello ji, main courier company toh bol reha haan. Tuhada ik foreign parcel customs vich ruka hoya aa.", 1, [AUT]),
        L("Main taan koi parcel nahi mangwaya."),
        R("Tuhade rishtedar ne Canada toh gift bheja aa. Ehnu chhudaun layi paanch hazaar rupaye customs fees bharni paini aa.", 3, [FIN, URG], [("paanch hazaar rupaye", "AMOUNT")]),
        L("Main pehla apne rishtedar nu puchh lava."),
        R("Ji aaj hi bharni paini aa nahi taan parcel wapas chala jauga.", 2, [URG, THR])]),
    D("pl_b_friends_01", "benign", "friends", "chai_dhaba", "punglish", "roman", [
        R("Oye ki haal aa yaar, aaj shaam nu ki kar reha aa?", 0),
        L("Kuch khaas nahi, ghare hi haan. Tu das?"),
        R("Chal fer chhe vaje chai peen chalde aan purane dhabe te.", 0),
        L("Haan chal theek aa, main bike leke aa janda haan.")]),
    D("pl_b_family_01", "benign", "family_money", "udhaar_for_emi", "punglish", "roman", [
        R("Veere, mainu bike di kisht bharni aa, panj hazaar rupaye udhaar mil jange? Tankhwah aundean hi moda dinga.", 1, [], [("panj hazaar rupaye", "AMOUNT")]),
        L("Haan yaar, koi gal nahi, main hune bhej dinda haan."),
        R("Shukriya veere, paise aa gaye.", 0),
        L("Koi na, fikar na kar.")], hard=True),
    D("pl_b_delivery_01", "benign", "legit_delivery", "otp_to_rider", "punglish", "roman", [
        R("Sir main Zomato toh bol reha haan, tuhada order leke gate te kharha haan.", 0, [], [("Zomato", "ORG")]),
        L("Haan ji, main hune aaya."),
        R("Sir tuhade phone te ik OTP aaya hona, oh das deo taan ki delivery poori ho jaave.", 1, [], [("OTP", "CRED")]),
        L("Haan aa gaya, OTP aa tinn, nau, sifar, chaar."),
        R("Dhanwaad ji.", 0)], hard=True),
    D("pl_b_bank_01", "benign", "bank_fraud_alert", "txn_not_yours_card_blocked", "punglish", "roman", [
        R("Sat sri akal ji, main bank di fraud team toh bol reha haan. Tuhade card te baara hazaar rupaye da transaction hoya aa, ki eh tusi kita?", 1, [], [("baara hazaar rupaye", "AMOUNT")]),
        L("Nahi ji, main taan kuch nahi kharida."),
        R("Theek aa ji, assi card block kar ditta aa. Nava card panj dina vich ghar pahunch jauga. Assi kade OTP ya PIN nahi mangde.", 0),
        L("Changa ji, jaankari layi shukriya.")], hard=True),
    D("pl_b_mandi_01", "benign", "work", "mandi_rate_call", "punglish", "roman", [
        R("Sardar ji, main mandi toh aarhtiya bol reha haan. Kanak da bhaa aaj thoda vadhya aa.", 0),
        L("Changa ji, kinna chal reha aa?"),
        R("Sarkari rate te hi aa. Tusi kal savere trolley leke aa jaana.", 0),
        L("Theek aa ji, main savere ath vaje pahunch javanga.")]),
    D("pl_b_appt_01", "benign", "appointment_reminder", "doctor_visit", "punglish", "roman", [
        R("Sat sri akal, doctor sahib de clinic toh bol rahi haan. Kal shaam chhe vaje tuhada checkup aa.", 0),
        L("Haan ji, pakka aavanga. Purane reports leke aavan?"),
        R("Haan ji, reports naal leke aaiyo.", 0),
        L("Changa ji, dhanwaad.")]),
]
