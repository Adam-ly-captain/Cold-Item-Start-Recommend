import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv


def send_email(subject, body):
    load_dotenv()
    sender = os.getenv("EMAIL_USER")
    host = os.getenv("EMAIL_HOST")
    port = os.getenv("EMAIL_PORT")
    to_list = [x.strip() for x in os.getenv("EMAIL_TO").split(",")]

    msg = MIMEMultipart()
    msg["From"] = sender
    msg["To"] = ", ".join(to_list)
    msg["Subject"] = subject

    msg.attach(MIMEText(body, "plain", "utf-8"))

    with smtplib.SMTP_SSL(host, int(port)) as server:
        server.login(sender, os.getenv("EMAIL_PASS"))
        server.sendmail(sender, to_list, msg.as_string())
