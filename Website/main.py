import streamlit as st
from modules import predictctg, predictval
from Ultrasound import CSM, mcc_edge, ellip_fit, draw_ellip
import torch
import pandas as pd
import openai
from PIL import Image
import cv2
import numpy as np


st.set_page_config(layout="wide")
st.title("Fetal Health Prognastic System")

def genprompt(prompt):
    openai.api_key = '<open_api_key>' # Enter your API key here

    # Make a request to the OpenAI API
    temp = "pre-trained-davinci"
    response = openai.Completion.create(
        engine="text-davinci-003",  # You can also use other available engines
        prompt=prompt,
        max_tokens=1000  # Adjust as needed
    )

    # Extract and print the generated text from the response
    generated_text = response['choices'][0]['text']
    return generated_text

def callopenai(nsp, clas, values):
    nspdata = {
        1 :"Normal",
        2 : "Suspicious",
        3 : "Pathological"
    }
    classdata = {
        1 : "calm sleep",
        2 : "REM sleep",
        3 : "calm vigilance",
        4 : "active vigilance",
        5 : "shift pattern (A or Susp with shifts)",
        6 : "accelerative/decelerative pattern (stress situation)",
        7 : "decelerative pattern (vagal stimulation)",
        8 : "largely decelerative pattern",
        9 : "flat-sinusoidal pattern (pathological state)",
        10 : "suspect pattern"
    }
    prompt = f"""
    You are a virtual medical assistant who specialises in Cardiotocography,
    This is the data read from the CTG :
    
    [LBE, LB, AC, FM, UC, ASTV, mSTV, ALTV, mLTV, DL, DS, DP, DR, Width, Min, Max, Nmax, Nzeros, Mode, Mean, Median, Variance, Tendency]
    {values}
    accordingly to the data,
    from this data it is found that fetal heart rate is {nspdata[nsp]} and the fetal distress is {classdata[clas]}
    {classdata[clas]} also mention what does this mean
    Write a detailed description dont mention any data table or characteristics,Give a description of the fetal heart rate and fetal distress, and also give the possible complications, give the text in README format
    Give data in README format
    put a Heading "Fetal Heart Rate", mention they type, and tell what values are causing this and and next put a heading on "Fetal Distress" mention the type and explain about it, and lastly mention "Possible Complications" give description and just end it with a heading "Conclusion" and give a conclusion.
    """
    text = genprompt(prompt)
    return text


def updateCTG(info, screen):
    screen.subheader("Carditocography")
    col1, col2, col3, col4 = screen.columns(4)
    values = [None] * 21
    with col1:
        values[0] = st.number_input("Enter Basline Value (LB) :", min_value=0, max_value=300 )
        values[4] = st.number_input("Light Decelerations (DL) :", min_value=0.0000, max_value=50.0, step=0.001)
        values[8] = st.number_input("Mean Short Term Variability (MSTV) : ", min_value=0.0, max_value=100.0,step=0.001)
        values[12] = st.number_input("Min : ", min_value=0, max_value=500, step=1, )
        values[16] = st.number_input("Mode : ", min_value=0, max_value=500, step=1, )
        values[20] = st.number_input("Tendency :", min_value=-1, max_value=1,  step=1, value=0)
        
    with col2:
        values[1] = st.number_input("Enter Accelerations Value (AC) : ", min_value=0.0000, max_value=50.0, step=0.001)
        values[5] = st.number_input("Severe Decelerations (DS) :", min_value=0.0000, max_value=50.0, step=0.001)
        values[9] = st.number_input("Abnormal Long Term Variability (ALTV) : ", min_value=0, max_value=200, step=1)
        values[13] = st.number_input("Max : ", min_value=0, max_value=800, step=1 )
        values[17] = st.number_input("Mean : ", min_value=0, max_value=500, step=1 )

    with col3:
        values[2] = st.number_input("Enter Fetal Movement (FM) : ", min_value=0.0, max_value=50.0,step=0.001)
        values[6] = st.number_input("Prolongued Decelerations (DP) :", min_value=0.0000, max_value=50.0, step=0.001)
        values[10] = st.number_input("Mean long term variability (MLTV) :", min_value=0, max_value=200,  step=1)
        values[14] = st.number_input("Nmax : ", min_value=0, max_value=200, step=1, )
        values[18] = st.number_input("Median : ", min_value=0, max_value=800, step=1, )
        
    with col4:
        values[3] = st.number_input("Enter Uterine Contractions (UC) : ", min_value=0.0000, max_value=50.0,step=0.001)
        values[7] = st.number_input("Abnormal Short Term Variability (ASTV) : ", min_value=0, max_value=200,  step=1)
        values[11] = st.number_input("Width : ", min_value=0, max_value=500, step=1)
        values[15] = st.number_input("Nzeros :", min_value=0, max_value=200, step=1)
        values[19] = st.number_input("Variance : ", min_value=0, max_value=200, step=1)
        
    # info.code("""# This is the best shit ever seen and tasted in my whole life""", language="markup")
    

    if screen.button("Submit"):
        (nsp, clas) = predictctg(values)
        nsptext = ["Normal", "Suspect", "Pathological"]
        classtext = ["calm sleep", "REM sleep", "calm vigilance", "active vigilance", "shift pattern (A or Susp with shifts)", "accelerative/decelerative pattern (stress situation)", "decelerative pattern (vagal stimulation)", "largely decelerative pattern", "flat-sinusoidal pattern (pathological state)", "suspect pattern"]
        info.write(f"NSP : {nsptext[nsp - 1]} index : {nsp}")
        info.write(f"Morphological Pattern : {classtext[clas - 1]} index : {clas}")
        info.write(callopenai(nsp, clas, values))
        # info.code(callopenai(nsp, clas, values), language="markdown")
    
def updateInfo(screen):
    data = {
    'Abbreviation': ['LBE', 'LB', 'AC', 'FM', 'UC', 'ASTV', 'mSTV', 'ALTV', 'mLTV', 'DL', 'DS', 'DP', 'DR', 'Width', 'Min', 'Max', 'Nmax', 'Nzeros', 'Mode', 'Mean', 'Median', 'Variance', 'Tendency'],
    'Definition': [
        'Baseline Value (Medical Expert)',
        'Baseline Value (SisPorto)',
        'Accelerations (SisPorto)',
        'Foetal Movement (SisPorto)',
        'Uterine Contractions (SisPorto)',
        'Percentage of time with abnormal short term variability (SisPorto)',
        'Mean value of short term variability (SisPorto)',
        'Percentage of time with abnormal long term variability (SisPorto)',
        'Mean value of long term variability (SisPorto)',
        'Light Decelerations',
        'Severe Decelerations',
        'Prolongued Decelerations',
        'Severe Decelerations',
        'Histogram Width',
        'Low Frequency of the Histogram',
        'High Frequency of the Histogram',
        'Number of Histogram Peaks',
        'Number of Histogram Zeros',
        'Histogram Mode',
        'Histogram Mean',
        'Histogram Median',
        'Histogram Variance',
        'Histogram Tendency: -1=left assymetric; 0=symmetric; 1=right assymetric'
    ]
}

    df = pd.DataFrame(data)

    # Streamlit App
    screen.title('Measurements definition and abbreviations')
    screen.table(df)
    
    data_classification = {
    'Classification': ['A', 'B', 'C', 'D', 'SH', 'AD', 'DE', 'LD', 'FS', 'SUSP', 'CLASS', 'NSP'],
    'Definition': [
        'Calm Sleep',
        'REM Sleep',
        'Calm Vigilance',
        'Active Vigilance',
        'Shift Pattern (A or Susp with shifts)',
        'Accelerative/Decelerative Pattern (Stress Situation)',
        'Decelerative Pattern (Vagal Stimulation)',
        'Largely Decelerative Pattern',
        'Flat-Sinusoidal Pattern (Pathological State)',
        'Suspect Pattern',
        'Class Code (1 to 10) for Classes A to SUSP',
        'Normal=1; Suspect=2; Pathologic=3'
    ]
}

    df_classification = pd.DataFrame(data_classification)

    # Streamlit App for Classifications
    screen.title('Types of Classifications')
    screen.table(df_classification)
    
def predict(model, image,device="cpu"):
    model.to(device)
    print("Using {} device".format(device))
    model.eval()

    # Resize factor
    k1 = 4
    w = int(768 / k1)
    h = int(512 / k1)


    img_name = image
    predict_name = img_name
    img_path =  img_name

    img = cv2.imread(img_path, 0)

    # Resize images
    input_img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    input_img = input_img.astype('float32')
    input_img = input_img / 255.0

    # To torch.tensor
    input_img = torch.from_numpy(input_img)
    input_img = input_img.unsqueeze(0)
    input_img = input_img.unsqueeze(0)

    input_img = input_img.to(device)

    # Predcit
    _, _, predict = model(input_img)
    predict = predict[0, 0, :, :]
    predict = predict.cpu().detach().numpy()
    predict = np.round(predict)

    # Save
    predict = predict * 255
    predict = predict.astype('uint8')

    return predict
    
def updateUS(screen):
    screen.subheader("Ultrasound")
    net_file = "./Models/US/test_model_csm.pth"
    net = CSM()
    net.load_state_dict(torch.load(net_file))
    
    uploaded_image = screen.file_uploader("Upload Ultrasound Image", type=["png", "jpg", "jpeg"])
    if uploaded_image is not None:
        image = Image.open(uploaded_image)
        image.save("./none.png")
        image = image.resize((768, 512))
        image = image.convert("L")
        image.save("./test.png")
        image_width = 400
        temp = cv2.imread("./none.png")
        height, width = temp.shape[:2]
        print(height, width)
        
        col1, col2, col3, col4, col5 = screen.columns(5)

        # Display the uploaded image with the specified width
        col2.image(uploaded_image, caption="Uploaded Image", use_column_width=False, width=image_width)
        screen.text("Image uploaded successfully")

        # Perform prediction and post-processing
        if screen.button("Process Image"):
            # Predict
            predicted_image = predict(net, "test.png", device='cpu')

            # Post-process
            edge_img = mcc_edge(predicted_image)

            # To save ellipse parameters
            results = []

            # upsample factor
            u = 16

            edge_img = edge_img
            xc, yc, theta, a, b = ellip_fit(edge_img)

            # Restore to original size with the factor 'u'
            xc = (xc + 0.5) * u - 0.5
            yc = (yc + 0.5) * u - 0.5
            a = a * u
            b = b * u
            # hc = 2 * np.pi * b + 4 * (a - b)  # HC
            h = (a-b)**2/(a+b)**2
            hc_ramanujan = np.pi * (a+b) * (1+ (3*h)/(10+ (4-3*h)**.5))

            results.append(['test.png', xc, yc, a, b, hc_ramanujan, theta])

            img_path = "test.png"
            img = cv2.imread(img_path,0)

            # Draw ellipse on the original image using predicted ellipse parameters
            visual_img = draw_ellip(xc, yc, a, b, theta, img, 'r')

            # Display results
            # Create three columns
            col1, col2, col3 = screen.columns(3)

            # Display the images in each column
            with col1:
                predicted_image = cv2.resize(predicted_image, (width, height),  interpolation=cv2.INTER_CUBIC   )
                st.image(predicted_image, caption="Predicted Image", use_column_width=True)

            with col2:
                edge_img = cv2.resize(edge_img, (width, height),  interpolation=cv2.INTER_CUBIC)
                st.image(edge_img, caption="Edge Image", use_column_width=True)

            with col3:
                st.image(visual_img, caption="Visualized Image", use_column_width=True)
            # Display the results of ellipse fitting

            # pixel_size_mm = 0.0612398400539  
            # final_HC = hc_ramanujan * pixel_size_mm
            # screen.write(f"Head Circumference : {final_HC} cm")
        
def updateBoth(info, screen):
    screen.subheader("Carditocography and Ultrasound")
    updateCTG(info, screen)
    updateUS(screen)

def findMissingValues(info, screen):
    screen.subheader("ASTV, ALTV, MSTV")
    col1, col2, col3, col4 = screen.columns(4)
    values = [None] * 21
    with col1:
        values[0] = st.number_input("Enter Basline Value (LB) :", min_value=0, max_value=300 )
        values[4] = st.number_input("Light Decelerations (DL) :", min_value=0.0000, max_value=50.0, step=0.001)
        values[12] = st.number_input("Min : ", min_value=0, max_value=500, step=1, )
        values[16] = st.number_input("Mode : ", min_value=0, max_value=500, step=1, )
        values[20] = st.number_input("Tendency :", min_value=-1, max_value=1,  step=1, value=0)
        
    with col2:
        values[1] = st.number_input("Enter Accelerations Value (AC) : ", min_value=0.0000, max_value=50.0, step=0.001)
        values[5] = st.number_input("Severe Decelerations (DS) :", min_value=0.0000, max_value=50.0, step=0.001)
        values[10] = st.number_input("Mean long term variability (MLTV) :", min_value=0, max_value=200,  step=1)
        values[13] = st.number_input("Max : ", min_value=0, max_value=800, step=1 )
        values[17] = st.number_input("Mean : ", min_value=0, max_value=500, step=1 )

    with col3:
        values[2] = st.number_input("Enter Fetal Movement (FM) : ", min_value=0.0, max_value=50.0,step=0.001)
        values[6] = st.number_input("Prolongued Decelerations (DP) :", min_value=0.0000, max_value=50.0, step=0.001)
        values[14] = st.number_input("Nmax : ", min_value=0, max_value=200, step=1, )
        values[18] = st.number_input("Median : ", min_value=0, max_value=800, step=1, )
        
    with col4:
        values[3] = st.number_input("Enter Uterine Contractions (UC) : ", min_value=0.0000, max_value=50.0,step=0.001)
        values[11] = st.number_input("Width : ", min_value=0, max_value=500, step=1)
        values[15] = st.number_input("Nzeros :", min_value=0, max_value=200, step=1)
        values[19] = st.number_input("Variance : ", min_value=0, max_value=200, step=1)
        

    if screen.button("Submit"):
        ASTV, MSTV, ALTV = predictval(values)
        info.write(f"Approximate predicted ASTV : {round(ASTV, 3)}")
        info.write(f"Approximate predicted MSTV : {round(MSTV,3)}")
        info.write(f"Approximate predicted ALTV : {round(ALTV,3)}")
        
        
        
        
        
col1, _, col2 = st.columns([300, 20, 999])
# _, col2 = _.columns([1, 999])

selected_option = col1.selectbox("Analyse Fetal through", ["Carditocography", "Ultrasound", "Both", "Find ASTV, ALTV, MSTV", "Information Hub"])
if selected_option == "Carditocography":
    updateCTG(col1, col2)
elif selected_option == "Ultrasound":
    updateUS(col2)
elif selected_option == "Both":
    updateBoth(col1, col2)
elif selected_option == "Information Hub":
    updateInfo(col2)
else:
    findMissingValues(col1, col2)