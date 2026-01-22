"""
EXECUTION ORDER: N/A (Utility function, imported by other scripts)

Utility function to check if a patient's diagnosis section contains text but no images.
"""
import zipfile
import re
import os
from xml.etree import ElementTree as ET

def find_text_only_diagnosis(folder_path):
    """Return True if the patient's 病历.docx diagnosis section contains text but no images."""
    docx_path = os.path.join(folder_path, "病历.docx")
    if not os.path.exists(docx_path):
        return False
    with zipfile.ZipFile(docx_path, 'r') as z:
        xml_content = z.read('word/document.xml').decode('utf-8')
        root = ET.fromstring(xml_content)
        in_diagnosis = False
        found_text = False
        found_image = False
        number_pattern = re.compile(r'^\d+\.$')
        diagnosis_end_pattern = re.compile(r'治疗计划|医嘱|处置意见')
        ns = {'v': 'urn:schemas-microsoft-com:vml'}
        for elem in root.iter():
            tag = elem.tag.split('}', 1)[-1] if '}' in elem.tag else elem.tag
            text = elem.text.strip() if elem.text and elem.text.strip() else ''
            if not in_diagnosis and "诊断" in text:
                in_diagnosis = True
                continue
            if in_diagnosis and diagnosis_end_pattern.search(text):
                break
            if not in_diagnosis:
                continue
            if tag == 'pict':
                imagedata = elem.find('.//v:imagedata', namespaces=ns)
                if imagedata is not None:
                    found_image = True
            elif tag == 't' and text and not number_pattern.match(text) and text not in ["", "、", "。"]:
                found_text = True
        return found_text and not found_image