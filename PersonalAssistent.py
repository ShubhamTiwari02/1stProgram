import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import subprocess
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import requests
import os
from dataclasses import dataclass
import openai
from abc import ABC, abstractmethod
import speech_recognition as sr
import pyttsx3
import threading
import queue
import time
from contextlib import contextmanager

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class AgentConfig:
    """Configuration for the AI agent"""
    openai_api_key: str
    email_smtp_server: str = "smtp.gmail.com"
    email_smtp_port: int = 587
    email_username: str = ""
    email_password: str = ""
    teams_webhook_url: str = ""
    calendar_api_endpoint: str = ""
    model_name: str = "gpt-4"
    # Voice settings
    voice_enabled: bool = True
    wake_word: str = "hey assistant"
    tts_rate: int = 200
    tts_volume: float = 0.9
    microphone_timeout: int = 5
    phrase_timeout: int = 1

class VoiceManager:
    """Handles voice recognition and text-to-speech"""
    
    def __init__(self, config: AgentConfig):
        self.config = config
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.tts_engine = pyttsx3.init()
        self.is_listening = False
        self.speech_queue = queue.Queue()
        
        # Configure TTS
        voices = self.tts_engine.getProperty('voices')
        if voices:
            # Try to use a female voice, fallback to first available
            female_voice = next((v for v in voices if 'female' in v.name.lower() or 'zira' in v.name.lower()), voices[0])
            self.tts_engine.setProperty('voice', female_voice.id)
        
        self.tts_engine.setProperty('rate', config.tts_rate)
        self.tts_engine.setProperty('volume', config.tts_volume)
        
        # Calibrate microphone
        self._calibrate_microphone()
    
    def _calibrate_microphone(self):
        """Calibrate microphone for ambient noise"""
        try:
            with self.microphone as source:
                logger.info("Calibrating microphone for ambient noise...")
                self.recognizer.adjust_for_ambient_noise(source, duration=2)
                logger.info("Microphone calibrated")
        except Exception as e:
            logger.error(f"Failed to calibrate microphone: {e}")
    
    def speak(self, text: str):
        """Convert text to speech"""
        try:
            if self.config.voice_enabled:
                logger.info(f"Speaking: {text}")
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
        except Exception as e:
            logger.error(f"TTS error: {e}")
    
    def listen_for_wake_word(self) -> bool:
        """Listen for wake word"""
        try:
            with self.microphone as source:
                logger.info(f"Listening for wake word: '{self.config.wake_word}'")
                audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=3)
            
            text = self.recognizer.recognize_google(audio).lower()
            logger.info(f"Heard: {text}")
            
            return self.config.wake_word.lower() in text
        except sr.WaitTimeoutError:
            return False
        except sr.UnknownValueError:
            return False
        except Exception as e:
            logger.error(f"Wake word detection error: {e}")
            return False
    
    def listen_for_command(self) -> Optional[str]:
        """Listen for voice command after wake word"""
        try:
            with self.microphone as source:
                logger.info("Listening for command...")
                self.speak("Yes, how can I help you?")
                audio = self.recognizer.listen(
                    source, 
                    timeout=self.config.microphone_timeout,
                    phrase_time_limit=10
                )
            
            text = self.recognizer.recognize_google(audio)
            logger.info(f"Command received: {text}")
            return text
        
        except sr.WaitTimeoutError:
            self.speak("I didn't hear anything. Please try again.")
            return None
        except sr.UnknownValueError:
            self.speak("Sorry, I couldn't understand what you said.")
            return None
        except Exception as e:
            logger.error(f"Command recognition error: {e}")
            self.speak("Sorry, there was an error with voice recognition.")
            return None
    
    def start_continuous_listening(self, callback_func):
        """Start continuous listening in background thread"""
        def listen_loop():
            logger.info("Starting continuous voice listening...")
            self.speak("Voice assistant is now active. Say 'hey assistant' to get my attention.")
            
            while self.is_listening:
                try:
                    if self.listen_for_wake_word():
                        logger.info("Wake word detected!")
                        command = self.listen_for_command()
                        if command:
                            # Run callback in thread to avoid blocking
                            threading.Thread(
                                target=lambda: asyncio.run(callback_func(command)),
                                daemon=True
                            ).start()
                    time.sleep(0.1)  # Small delay to prevent excessive CPU usage
                except Exception as e:
                    logger.error(f"Continuous listening error: {e}")
                    time.sleep(1)
        
        self.is_listening = True
        self.listen_thread = threading.Thread(target=listen_loop, daemon=True)
        self.listen_thread.start()
    
    def stop_listening(self):
        """Stop continuous listening"""
        self.is_listening = False
        self.speak("Voice assistant deactivated.")
        logger.info("Voice listening stopped")

class ToolBase(ABC):
    """Base class for agent tools"""
    
    @abstractmethod
    async def execute(self, **kwargs) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        pass

class VoiceTool(ToolBase):
    """Tool for voice-related operations"""
    
    def __init__(self, voice_manager: VoiceManager):
        self.voice_manager = voice_manager
    
    async def execute(self, action: str, **kwargs) -> Dict[str, Any]:
        if action == "speak":
            return await self._speak(**kwargs)
        elif action == "start_listening":
            return await self._start_listening(**kwargs)
        elif action == "stop_listening":
            return await self._stop_listening(**kwargs)
        else:
            return {"status": "error", "message": "Unknown voice action"}
    
    async def _speak(self, text: str, **kwargs) -> Dict[str, Any]:
        try:
            self.voice_manager.speak(text)
            return {"status": "success", "message": f"Spoke: {text}"}
        except Exception as e:
            logger.error(f"Failed to speak: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _start_listening(self, **kwargs) -> Dict[str, Any]:
        try:
            # This would be handled by the main agent
            return {"status": "success", "message": "Voice listening activated"}
        except Exception as e:
            logger.error(f"Failed to start listening: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _stop_listening(self, **kwargs) -> Dict[str, Any]:
        try:
            self.voice_manager.stop_listening()
            return {"status": "success", "message": "Voice listening deactivated"}
        except Exception as e:
            logger.error(f"Failed to stop listening: {e}")
            return {"status": "error", "message": str(e)}
    
    def get_description(self) -> str:
        return "Handle text-to-speech and voice recognition operations"

class EmailTool(ToolBase):
    """Tool for sending emails"""
    
    def __init__(self, config: AgentConfig):
        self.config = config
    
    async def execute(self, to_email: str, subject: str, body: str, **kwargs) -> Dict[str, Any]:
        try:
            msg = MIMEMultipart()
            msg['From'] = self.config.email_username
            msg['To'] = to_email
            msg['Subject'] = subject
            
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(self.config.email_smtp_server, self.config.email_smtp_port)
            server.starttls()
            server.login(self.config.email_username, self.config.email_password)
            text = msg.as_string()
            server.sendmail(self.config.email_username, to_email, text)
            server.quit()
            
            return {"status": "success", "message": f"Email sent to {to_email}"}
        except Exception as e:
            logger.error(f"Failed to send email: {e}")
            return {"status": "error", "message": str(e)}
    
    def get_description(self) -> str:
        return "Send emails to specified recipients with subject and body"

class CalendarTool(ToolBase):
    """Tool for managing calendar/meetings"""
    
    def __init__(self, config: AgentConfig):
        self.config = config
    
    async def execute(self, action: str, **kwargs) -> Dict[str, Any]:
        if action == "create_meeting":
            return await self._create_meeting(**kwargs)
        elif action == "list_meetings":
            return await self._list_meetings(**kwargs)
        else:
            return {"status": "error", "message": "Unknown calendar action"}
    
    async def _create_meeting(self, title: str, start_time: str, duration_minutes: int = 60, 
                            attendees: List[str] = None, **kwargs) -> Dict[str, Any]:
        try:
            # This is a placeholder - integrate with your calendar system (Outlook, Google Calendar, etc.)
            # For Outlook, you might use the Microsoft Graph API
            # For Google Calendar, use the Google Calendar API
            
            meeting_data = {
                "title": title,
                "start_time": start_time,
                "duration_minutes": duration_minutes,
                "attendees": attendees or []
            }
            
            # Example using subprocess to create Outlook meeting (Windows)
            if os.name == 'nt':  # Windows
                # Create .vcs file for calendar import
                vcs_content = self._create_vcs_content(meeting_data)
                with open("temp_meeting.vcs", "w") as f:
                    f.write(vcs_content)
                subprocess.run(["start", "temp_meeting.vcs"], shell=True)
            
            return {"status": "success", "message": f"Meeting '{title}' created", "data": meeting_data}
        except Exception as e:
            logger.error(f"Failed to create meeting: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _list_meetings(self, date: str = None, **kwargs) -> Dict[str, Any]:
        # Placeholder for listing meetings
        # Integrate with your calendar API
        return {"status": "success", "message": "Feature not yet implemented"}
    
    def _create_vcs_content(self, meeting_data: Dict) -> str:
        """Create VCS calendar file content"""
        return f"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//AI Agent//Meeting Creator//EN
BEGIN:VEVENT
UID:{datetime.now().strftime('%Y%m%d%H%M%S')}@aiagent
DTSTART:{meeting_data['start_time']}
DTEND:{meeting_data['start_time']}
SUMMARY:{meeting_data['title']}
DESCRIPTION:Meeting created by AI Agent
END:VEVENT
END:VCALENDAR"""
    
    def get_description(self) -> str:
        return "Create and manage calendar meetings and appointments"

class TeamsTool(ToolBase):
    """Tool for Microsoft Teams integration"""
    
    def __init__(self, config: AgentConfig):
        self.config = config
    
    async def execute(self, action: str, **kwargs) -> Dict[str, Any]:
        if action == "send_message":
            return await self._send_message(**kwargs)
        elif action == "ping_user":
            return await self._ping_user(**kwargs)
        else:
            return {"status": "error", "message": "Unknown Teams action"}
    
    async def _send_message(self, message: str, channel_webhook: str = None, **kwargs) -> Dict[str, Any]:
        try:
            webhook_url = channel_webhook or self.config.teams_webhook_url
            
            payload = {
                "text": message,
                "title": "AI Agent Notification"
            }
            
            response = requests.post(webhook_url, json=payload)
            response.raise_for_status()
            
            return {"status": "success", "message": "Teams message sent"}
        except Exception as e:
            logger.error(f"Failed to send Teams message: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _ping_user(self, user_email: str, message: str, **kwargs) -> Dict[str, Any]:
        try:
            # For direct user pings, you'll need Microsoft Graph API integration
            # This is a simplified version using webhook
            formatted_message = f"@{user_email}: {message}"
            return await self._send_message(formatted_message)
        except Exception as e:
            logger.error(f"Failed to ping user: {e}")
            return {"status": "error", "message": str(e)}
    
    def get_description(self) -> str:
        return "Send messages and ping users in Microsoft Teams"

class SystemTool(ToolBase):
    """Tool for system operations"""
    
    async def execute(self, action: str, **kwargs) -> Dict[str, Any]:
        if action == "run_command":
            return await self._run_command(**kwargs)
        elif action == "open_application":
            return await self._open_application(**kwargs)
        else:
            return {"status": "error", "message": "Unknown system action"}
    
    async def _run_command(self, command: str, **kwargs) -> Dict[str, Any]:
        try:
            # Security check - whitelist allowed commands
            allowed_commands = ["dir", "ls", "date", "time", "whoami"]
            if not any(command.startswith(cmd) for cmd in allowed_commands):
                return {"status": "error", "message": "Command not allowed for security reasons"}
            
            result = subprocess.run(command, shell=True, capture_output=True, text=True)
            return {"status": "success", "output": result.stdout, "error": result.stderr}
        except Exception as e:
            logger.error(f"Failed to run command: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _open_application(self, app_name: str, **kwargs) -> Dict[str, Any]:
        try:
            if os.name == 'nt':  # Windows
                subprocess.run(["start", app_name], shell=True)
            else:  # Unix/Linux/MacOS
                subprocess.run(["open" if os.name == 'posix' else "xdg-open", app_name])
            
            return {"status": "success", "message": f"Opened {app_name}"}
        except Exception as e:
            logger.error(f"Failed to open application: {e}")
            return {"status": "error", "message": str(e)}
    
    def get_description(self) -> str:
        return "Execute system commands and open applications"

class PersonalAIAgent:
    """Main AI Agent class with voice capabilities"""
    
    def __init__(self, config: AgentConfig):
        self.config = config
        self.client = openai.OpenAI(api_key=config.openai_api_key)
        
        # Initialize voice manager
        self.voice_manager = VoiceManager(config) if config.voice_enabled else None
        
        # Initialize tools
        self.tools = {
            "email": EmailTool(config),
            "calendar": CalendarTool(config),
            "teams": TeamsTool(config),
            "system": SystemTool()
        }
        
        # Add voice tool if voice is enabled
        if self.voice_manager:
            self.tools["voice"] = VoiceTool(self.voice_manager)
        
        # Tool descriptions for the AI model
        self.tool_descriptions = {
            name: tool.get_description() 
            for name, tool in self.tools.items()
        }
        
        self.is_voice_mode = False
    
    async def start_voice_mode(self):
        """Start voice interaction mode"""
        if not self.voice_manager:
            print("Voice mode is not enabled in configuration")
            return
        
        self.is_voice_mode = True
        print("Starting voice mode...")
        
        # Start continuous listening
        self.voice_manager.start_continuous_listening(self._handle_voice_command)
        
        # Keep the main thread alive
        try:
            while self.is_voice_mode:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            self.stop_voice_mode()
    
    def stop_voice_mode(self):
        """Stop voice interaction mode"""
        self.is_voice_mode = False
        if self.voice_manager:
            self.voice_manager.stop_listening()
        print("Voice mode stopped")
    
    async def _handle_voice_command(self, command: str):
        """Handle voice command and respond with speech"""
        try:
            logger.info(f"Processing voice command: {command}")
            
            # Check for exit commands
            if any(phrase in command.lower() for phrase in ["stop listening", "quit", "goodbye", "sleep"]):
                self.voice_manager.speak("Goodbye! Voice mode is now off.")
                self.stop_voice_mode()
                return
            
            # Process the command
            response = await self.process_request(command)
            
            # Speak the response
            if self.voice_manager:
                # Clean up response for better speech (remove special characters, etc.)
                clean_response = self._clean_text_for_speech(response)
                self.voice_manager.speak(clean_response)
                
        except Exception as e:
            logger.error(f"Error handling voice command: {e}")
            if self.voice_manager:
                self.voice_manager.speak("Sorry, I encountered an error processing your request.")
    
    def _clean_text_for_speech(self, text: str) -> str:
        """Clean text to make it more suitable for speech synthesis"""
        # Remove or replace characters that don't sound good when spoken
        import re
        
        # Replace common abbreviations
        text = re.sub(r'\bemail\b', 'e-mail', text, flags=re.IGNORECASE)
        text = re.sub(r'\bAPI\b', 'A P I', text)
        text = re.sub(r'\bURL\b', 'U R L', text)
        
        # Remove excessive punctuation
        text = re.sub(r'[^\w\s\.\?\!\,\;\:]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Limit length for better speech flow
        if len(text) > 200:
            sentences = text.split('.')
            text = '. '.join(sentences[:2]) + '.'
        
        return text
    
    async def process_request(self, user_input: str, is_voice: bool = False) -> str:
        """Process user request and execute appropriate actions"""
        try:
            # Analyze the request with AI
            analysis = await self._analyze_request(user_input)
            
            # Execute the planned actions
            results = []
            for action in analysis.get("actions", []):
                result = await self._execute_action(action)
                results.append(result)
            
            # Generate response (optimized for voice if needed)
            response = await self._generate_response(user_input, results, is_voice)
            return response
            
        except Exception as e:
            logger.error(f"Error processing request: {e}")
            return f"Sorry, I encountered an error: {str(e)}"
    
    async def _analyze_request(self, user_input: str) -> Dict[str, Any]:
        """Analyze user request and plan actions"""
        system_prompt = f"""
        You are a personal AI assistant that can help with:
        {json.dumps(self.tool_descriptions, indent=2)}
        
        Analyze the user request and return a JSON response with planned actions.
        Format: {{"actions": [{{"tool": "tool_name", "action": "action_name", "parameters": {{}}}}, ...]}}
        
        Examples:
        - "Send an email to john@example.com about the meeting" -> {{"actions": [{{"tool": "email", "action": "execute", "parameters": {{"to_email": "john@example.com", "subject": "Meeting", "body": "..."}}}}]}}
        - "Schedule a meeting for tomorrow at 2pm" -> {{"actions": [{{"tool": "calendar", "action": "execute", "parameters": {{"action": "create_meeting", "title": "Meeting", "start_time": "..."}}}}]}}
        - "Ping Sarah on Teams" -> {{"actions": [{{"tool": "teams", "action": "execute", "parameters": {{"action": "ping_user", "user_email": "sarah@company.com", "message": "Hello"}}}}]}}
        """
        
        response = self.client.chat.completions.create(
            model=self.config.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ],
            temperature=0.1
        )
        
        try:
            return json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            return {"actions": []}
    
    async def _execute_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single action"""
        tool_name = action.get("tool")
        parameters = action.get("parameters", {})
        
        if tool_name not in self.tools:
            return {"status": "error", "message": f"Unknown tool: {tool_name}"}
        
        tool = self.tools[tool_name]
        return await tool.execute(**parameters)
    
    async def _generate_response(self, user_input: str, results: List[Dict[str, Any]], is_voice: bool = False) -> str:
        """Generate natural language response"""
        response_style = "voice-optimized, conversational, and concise" if is_voice else "natural and helpful"
        
        system_prompt = f"""
        Generate a {response_style} response based on the user's request and the action results.
        {"Keep responses short and spoken-friendly for voice interaction." if is_voice else "Be concise and friendly."} 
        Report success/failure clearly.
        """
        
        context = f"User request: {user_input}\nAction results: {json.dumps(results, indent=2)}"
        
        response = self.client.chat.completions.create(
            model=self.config.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": context}
            ],
            temperature=0.3
        )
        
        return response.choices[0].message.content

# Example usage and setup
async def main():
    # Configuration
    config = AgentConfig(
        openai_api_key="your-openai-api-key",
        email_username="your-email@gmail.com",
        email_password="your-app-password",
        teams_webhook_url="your-teams-webhook-url",
        voice_enabled=True,
        wake_word="hey assistant",
        tts_rate=200,
        tts_volume=0.9
    )
    
    # Initialize agent
    agent = PersonalAIAgent(config)
    
    print("Personal AI Agent with Voice Commands!")
    print("Available modes:")
    print("1. Text mode - Type commands")
    print("2. Voice mode - Say 'hey assistant' followed by your command")
    print("3. Type 'quit' to exit")
    
    mode = input("\nChoose mode (text/voice): ").strip().lower()
    
    if mode == "voice":
        # Voice interaction mode
        print("\nStarting voice mode...")
        print("Say 'hey assistant' followed by your command")
        print("Say 'stop listening' or 'quit' to exit voice mode")
        print("Press Ctrl+C to force quit")
        
        try:
            await agent.start_voice_mode()
        except KeyboardInterrupt:
            agent.stop_voice_mode()
    else:
        # Text interaction mode
        print("\nText mode started! Type 'quit' to exit, 'voice' to switch to voice mode.")
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit']:
                break
            elif user_input.lower() == 'voice':
                print("Switching to voice mode...")
                try:
                    await agent.start_voice_mode()
                except KeyboardInterrupt:
                    agent.stop_voice_mode()
                print("Back to text mode. Type 'quit' to exit, 'voice' for voice mode.")
                continue
            
            if user_input:
                response = await agent.process_request(user_input)
                print(f"Agent: {response}")

if __name__ == "__main__":
    # Check if required voice libraries are available
    try:
        import speech_recognition as sr
        import pyttsx3
        print("Voice libraries loaded successfully!")
    except ImportError as e:
        print(f"Voice libraries not found: {e}")
        print("Install with: pip install speechrecognition pyttsx3 pyaudio")
    
    asyncio.run(main())