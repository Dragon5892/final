import json
import logging
import os
import time
import random
import uuid
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import BaseModel


# IMPORTANT: KEEP THIS COMMENT
# Follow these instructions when using this blueprint:
# - Note that the newest Gemini model series is "gemini-2.5-flash" or gemini-2.5-pro"
#   - do not change this unless explicitly requested by the user
# - Sometimes the google genai SDK has occasional type errors. You might need to run to validate, at time.  
# The SDK was recently renamed from google-generativeai to google-genai. This file reflects the new name and the new APIs.

# This API key is from Gemini Developer API Key, not vertex AI API Key
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

def gemini_with_retry(func, max_retries=5):
    """
    تنفيذ دالة Gemini مع إعادة المحاولة التلقائية عند 503 error
    """
    retry_delay = 1  # البداية بثانية واحدة
    
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            error_str = str(e).lower()
            # التحقق من أخطاء 503 أو "overloaded"
            if ("503" in error_str or "overloaded" in error_str or "unavailable" in error_str):
                if attempt == max_retries - 1:
                    logging.error(f"Maximum retry attempts ({max_retries}) reached for Gemini API")
                    raise e
                
                # إضافة عشوائية لتجنب التحميل المتزامن
                jitter = random.uniform(0, 1) 
                sleep_time = retry_delay + jitter
                
                logging.warning(f"Gemini API overloaded (attempt {attempt + 1}/{max_retries}), retrying in {sleep_time:.1f}s...")
                time.sleep(sleep_time)
                retry_delay = min(retry_delay * 2, 60)  # الحد الأقصى 60 ثانية
            else:
                # خطأ آخر، لا نعيد المحاولة
                raise e
    
    raise Exception("Maximum retry attempts reached")

def analyze_image(image_path: str, user_question: str = None) -> str:
    """تحليل الصور بواسطة Gemini AI مع إمكانية سؤال مخصص"""
    try:
        with open(image_path, "rb") as f:
            image_bytes = f.read()
            
        # تحديد نوع MIME بناءً على امتداد الملف
        file_extension = Path(image_path).suffix.lower()
        mime_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg', 
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.webp': 'image/webp'
        }
        mime_type = mime_types.get(file_extension, 'image/jpeg')
        
        # إعداد السؤال
        if user_question:
            prompt = f"أجب على السؤال التالي بناءً على الصورة: {user_question}"
        else:
            prompt = "حلل هذه الصورة بالتفصيل واذكر العناصر المهمة والسياق وأي جوانب ملحوظة باللغة العربية."
            
        def call_gemini():
            return client.models.generate_content(
                model="gemini-2.5-pro",
                contents=[
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type=mime_type,
                    ),
                    prompt,
                ],
            )
        
        response = gemini_with_retry(call_gemini)

        return response.text if response.text else "عذراً، لم أتمكن من تحليل الصورة."
        
    except Exception as e:
        logging.error(f"Error analyzing image: {e}")
        return f"حدث خطأ في تحليل الصورة: {str(e)}"


def analyze_video(video_path: str, user_question: str = None) -> str:
    """تحليل الفيديوهات بواسطة Gemini AI مع إمكانية سؤال مخصص"""
    try:
        with open(video_path, "rb") as f:
            video_bytes = f.read()
            
        # إعداد السؤال
        if user_question:
            prompt = f"أجب على السؤال التالي بناءً على الفيديو: {user_question}"
        else:
            prompt = "حلل هذا الفيديو بالتفصيل واذكر المحتوى والسياق وأي جوانب ملحوظة باللغة العربية."
            
        def call_gemini():
            return client.models.generate_content(
                model="gemini-2.5-pro",
                contents=[
                    types.Part.from_bytes(
                        data=video_bytes,
                        mime_type="video/mp4",
                    ),
                    prompt,
                ],
            )
        
        response = gemini_with_retry(call_gemini)

        return response.text if response.text else "عذراً، لم أتمكن من تحليل الفيديو."
        
    except Exception as e:
        logging.error(f"Error analyzing video: {e}")
        return f"حدث خطأ في تحليل الفيديو: {str(e)}"


def generate_image(prompt: str, output_dir: str = "generated_images") -> tuple[str, str]:
    """إنتاج الصور بواسطة Gemini AI"""
    try:
        # إنشاء مجلد الإخراج إذا لم يكن موجوداً
        Path(output_dir).mkdir(exist_ok=True)
        
        # إنشاء اسم ملف فريد
        unique_id = str(uuid.uuid4())[:8]
        image_filename = f"generated_image_{unique_id}.png"
        image_path = os.path.join(output_dir, image_filename)
        
        # تحسين النص للحصول على أفضل النتائج
        enhanced_prompt = f"أنشئ صورة عالية الجودة: {prompt}"
        
        def call_gemini():
            return client.models.generate_content(
                # IMPORTANT: only this gemini model supports image generation
                model="gemini-2.0-flash-preview-image-generation",
                contents=enhanced_prompt,
                config=types.GenerateContentConfig(
                    response_modalities=['TEXT', 'IMAGE']))
        
        response = gemini_with_retry(call_gemini)

        if not response.candidates:
            return None, "لم يتمكن Gemini من إنتاج الصورة."

        try:
            content = response.candidates[0].content
            if not content or not content.parts:
                return None, "لم يتم إنتاج محتوى صالح."

            for part in content.parts:
                if part.text:
                    # طباعة وصف الصورة المولدة
                    print(f"وصف الصورة: {part.text}")
                elif part.inline_data and part.inline_data.data:
                    with open(image_path, 'wb') as f:
                        f.write(part.inline_data.data)
                    return image_path, f"تم إنتاج الصورة بنجاح وحفظها في: {image_filename}"
                    
            return None, "لم يتم العثور على بيانات الصورة في الاستجابة."
            
        except Exception as e:
            return None, f"خطأ في معالجة الاستجابة: {str(e)}"
            
    except Exception as e:
        logging.error(f"Error generating image: {e}")
        return None, f"حدث خطأ في إنتاج الصورة: {str(e)}"


def analyze_document_with_image(text_content: str, image_path: str, user_question: str) -> str:
    """تحليل المستندات مع الصور للحصول على إجابات شاملة"""
    try:
        with open(image_path, "rb") as f:
            image_bytes = f.read()
            
        file_extension = Path(image_path).suffix.lower()
        mime_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg', 
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.webp': 'image/webp'
        }
        mime_type = mime_types.get(file_extension, 'image/jpeg')
        
        prompt = f"""
        لديك محتوى نصي من المنهج والصورة المرفقة. أجب على السؤال التالي بناءً على كليهما:
        
        السؤال: {user_question}
        
        المحتوى النصي:
        {text_content[:10000]}  # تحديد النص لتجنب تجاوز الحد
        
        يرجى تحليل الصورة والنص معاً وتقديم إجابة شاملة باللغة العربية.
        """
        
        def call_gemini():
            return client.models.generate_content(
                model="gemini-2.5-pro",
                contents=[
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type=mime_type,
                    ),
                    prompt,
                ],
            )
        
        response = gemini_with_retry(call_gemini)

        return response.text if response.text else "عذراً، لم أتمكن من تحليل المحتوى."
        
    except Exception as e:
        logging.error(f"Error analyzing document with image: {e}")
        return f"حدث خطأ في تحليل المحتوى: {str(e)}"