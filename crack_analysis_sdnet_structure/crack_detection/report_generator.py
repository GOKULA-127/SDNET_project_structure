from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
import os


def generate_report(
        image_name,
        prediction,
        confidence,
        crack_ratio,
        crack_length,
        crack_width,
        severity,
        risk,
        action):


    pdf_name = "Structural_Crack_Assessment_Report.pdf"

    c = canvas.Canvas(pdf_name, pagesize=A4)

    width, height = A4


    # -------------------------
    # Title
    # -------------------------

    c.setFont("Helvetica-Bold",18)

    c.drawCentredString(width/2, height-50,
    "AI-Based Structural Crack Detection and Risk Assessment Report")


    c.setFont("Helvetica",10)

    c.drawString(50,height-80,f"Analyzed Image: {image_name}")


    # -------------------------
    # Images
    # -------------------------

    y = height - 350

    c.drawImage("original_image.png",50,y,200,150)

    c.drawImage("gradcam_image.png",300,y,200,150)


    y2 = y - 200

    c.drawImage("crack_highlight.png",50,y2,200,150)

    c.drawImage("risk_map.png",300,y2,200,150)


    # -------------------------
    # Analysis Section
    # -------------------------

    text_y = y2 - 50

    c.setFont("Helvetica-Bold",14)

    c.drawString(50,text_y,"Structural Crack Analysis")


    c.setFont("Helvetica",11)

    text_y -= 30
    c.drawString(50,text_y,f"Prediction: {prediction}")

    text_y -= 20
    c.drawString(50,text_y,f"Confidence: {confidence} %")

    text_y -= 20
    c.drawString(50,text_y,f"Crack Area: {crack_ratio} %")

    text_y -= 20
    c.drawString(50,text_y,f"Estimated Crack Length: {crack_length} pixels")

    text_y -= 20
    c.drawString(50,text_y,f"Estimated Crack Width: {crack_width} pixels")

    text_y -= 20
    c.drawString(50,text_y,f"Severity Level: {severity}")

    text_y -= 20
    c.drawString(50,text_y,f"Risk Level: {risk}")


    text_y -= 40

    c.setFont("Helvetica-Bold",12)
    c.drawString(50,text_y,"Recommended Action")

    text_y -= 20

    c.setFont("Helvetica",11)
    c.drawString(50,text_y,action)


    c.save()

    print("\nPDF REPORT GENERATED")
    print("Saved as:", pdf_name)