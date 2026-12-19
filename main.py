# Required libraries installation:
# pip3 install opencv-python pyautogui
import cv2 
import time
import pyautogui 
import webbrowser
import os

def send_whatsapp_message():
    """
    Send an automated message via WhatsApp Web.
    Called when motion is detected and performs the following steps:
    1. Builds a message with a date/time stamp 
    2. Opens WhatsApp Web
    3. Sends the message 
    4. Closes the browser tab
    """

    # Recipient phone number - must include the country code 
    phone_number = '+90ENTER_NUMBER_HERE'

    # Get current date and time (day hour:minute format)
    time_stamp = time.strftime("%d %H:%M")

    # Build the alert message text
    message = f"Motion detected! Date/Time: {time_stamp}"

    # Build the Whatsapp Web URL
    web_url = f"https://web.whatsapp.com/send?phone={phone_number}&text={message}"

    try:
        # Log start of sending process
        print(f"[INFO] Sending WhatsApp message: {message}")

        # Open WhatsApp Web in the default browser
        webbrowser.open(web_url)

        # Wait for WhatsApp Web to load (adjust according to connection speed)
        time.sleep(20)

        # Press Enter to send the message 
        pyautogui.press("enter")

        # Wait for the message to be delivered
        time.sleep(5)

        # Close the browser tab (Ctrl+W)
        pyautogui.hotkey("command", "w")

        # Short pause after closing the tab
        time.sleep(2)

        # Log successful delivery
        print("[INFO] WhatsApp message sent!") 
        return True
    except Exception as e:      
        # Log errors during sending
        print("[ERROR] Failed to send WhatsApp message:", e)
        return False

def main():
    """
    Main application loop.
    Reads camera frames, detects motion, and sends a WhatsApp message when needed.
    """
    #Default pause between PyAutoGUI actions
    pyautogui.PAUSE = 1.5

    # Start the dafault camera (usually built-in webcam on laptops)
    cap = cv2.VideoCapture(0)

    # Exit if the camera cannot be opened 
    if not cap.isOpened():
        print("[ERROR] Could not open camera!")
        return

    # Configure the MOG2 background subtractor algorithm 
    backSub = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=25,
        detectShadows=True
    )

    # Track the timestamp of the last detected motion alert
    last_motion_time = 0

    # Minimum cooldown between two messages (anti-spam)
    cooldown = 60

    while True:
        # Read a new frame from the camera 
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera!")
            break

        # Motion detection processing pipeline
        fgMask = backSub.apply(frame) # Find pixels differing from the background

        _, thresh = cv2.threshold(fgMask, 250, 255, cv2.THRESH_BINARY)
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)

        # Find outer contours of motion regions 
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE )
        motion_detected = False

        # Check each detected contour area
        for contour in contours:
            if cv2.contourArea(contour) < 1500: #ignore very small movements
                continue
            motion_detected = True
            break

        # Get current timestamp
        current_time = time.time()

        # Trigger alert if motions is detected and cooldown has passed
        if motion_detected and (current_time - last_motion_time > cooldown):
            print("[INFO] Motion detected!")

            # Attempt to send the WhatsApp message
            if send_whatsapp_message():
                last_motion_time = current_time 
                cv2.putText(
                    frame,
                    "Motion Detected!",
                    (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )
            else:
                print("[WARN] Failed to send message, retrying...")
                time.sleep(5)
        else:
            cv2.putText(
                frame, 
                "No Motion",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

        # Show live camera feed and foreground mask 
        cv2.imshow("Camera", frame)
        cv2.imshow("Motion Mask", thresh)

        # Exit loop when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# Script entry point
if __name__ == "__main__":
    main()
