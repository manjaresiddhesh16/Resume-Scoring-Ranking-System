import os
import json
from groq import Groq
from pathlib import Path
from pydantic import BaseModel,Field, ConfigDict
from dotenv import load_dotenv
from typing import Optional
from docx import Document
from pypdf import PdfReader

load_dotenv()
groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

class Education(BaseModel):
    model_config = ConfigDict(extra="forbid")

    degree: str
    institution: str
    graduation_year: Optional[int]

class ResumeData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    email: Optional[str]
    summary: str
    education: Optional[list[Education]]
    skills: list[str]

class Skills(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    skill_name : str
    skill_weight : float

class JD_Skills(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skills_with_scores : list[Skills]

# extract text from pdf
def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

# extract text from docx
def read_docx(file_path):
    document = Document(file_path)
    text = ""
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"
    
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    text += cell.text + "\n"
    return text


resume_folder = Path("resumes")

# store resume's text data
Documents = []
for file_path in resume_folder.iterdir():
        if file_path.suffix.lower() not in [".pdf", ".docx"]:
            continue

        print("\nProcessing:", file_path.name)
        if file_path.suffix.lower() == ".pdf":
            Documents.append(read_pdf(file_path))

        if file_path.suffix.lower() == ".docx":
            Documents.append(read_docx(file_path))

# for doc in Documents:
#     print(doc)

jd_folder = Path("JD")
jd_details = ""
for jd_path in jd_folder.iterdir():
    if jd_path.suffix.lower() == ".pdf":
        jd_details += read_pdf(jd_path)

    if jd_path.suffix.lower() == ".docx":
        jd_details += read_docx(jd_path)

    continue

    
def extract_skills(jd_details):
    messages = [
        {
            "role":"system",
            "content":"""you have given a task to extract information from the job description provided by the user. extract info available in job decription only, do not modify the information. if there is small change like character case or spelling mistake, only then correct it and add it to the job description. look carefully for the required skills mention and preferred skills mentioned, assign a bit higher scores to required skills than preferred skills.
            Consider every programming language as a separate skill
            If skill is in required skill, give 10 or 9 points. if it is in preferred or other give points like 8,6,7.
            if the skill name is not written properly or it is too long with other words in it, extract a suitable skill name from it. for example, write DSA for data structures and algorightms. SDLC for Basic Understanding of Software Development Lifecycle (SDLC).
             SQL for Database Systems (SQL). and many other skills like that """
        },
        {
            "role":"user",
            "content":f"extract the skills from the {jd_details}"
        }
    ]
    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        response_format={
            "type":"json_schema",
            "json_schema":{
                "name": "jd_schema",
                "strict":True,
                "schema":JD_Skills.model_json_schema()
            }
        }
    )

    structured_jd_skills = JD_Skills.model_validate_json(response.choices[0].message.content)

    return structured_jd_skills

extracted_skills = extract_skills(jd_details)
# print(extracted_skills)
skills_list = [skill.skill_name for skill in extracted_skills.skills_with_scores]



# with open("sample_resumes.json", "r") as f:
#     resumes = json.load(f)


# jd_skill_scores = {
#     "Python" : 10,
#     "SQL":9,
#     "MatPlotlib":9,
#     "Machine Learning":9,
#     "Data Structures":8,
#     "OOP":7,
#     "Git":8,
#     "Docker":8,
# }

schema = ResumeData.model_json_schema()

# print(schema)

# job_d = jd_skill_scores.model_json_schema()

def extract_info(doc):
    response = groq_client.chat.completions.create(
        model= "openai/gpt-oss-120b",
        messages=[
            {"role":"system",
            "content": """
                Extract resume information.
                if the skill name is not written properly or it is too long with other words in it, extract a suitable skill name from it. for example, write DSA for data structures and algorightms. SDLC for Basic Understanding of Software Development Lifecycle (SDLC).
                SQL for Database Systems (SQL). and many other skills like that
                Consider every programming language as a separate skill
                Do not invent information.
                Consider the skills written in project section, about section also
                If information is missing, use null or an empty list.
                """
            },
            {"role":"user",
            "content":f"Parse this resume and extract the information:\n\n{doc}."
            }

        ],
        response_format={
            "type": "json_schema",
            "json_schema":{
                "name":"resume",
                "strict":True,
                "schema": schema
            }
        }

    )

    parsed_resume = ResumeData.model_validate_json(
    response.choices[0].message.content
)

    return parsed_resume

structured_doc = []
for i, doc in enumerate(Documents[-4:]):
    resume = extract_info(doc)

    structured_doc.append({
        "id": str(i + 1),
        **resume.model_dump()
    })
# print(structured_doc)

scores = []

jd_skill_dict = {skill.skill_name.strip().lower() : skill.skill_weight for skill in extracted_skills.skills_with_scores}
# for skill in extracted_skills.skills_with_scores:
#     jd_skill_dict[skill.skill_name.strip().lower()] = skill.skill_weight

for resume in structured_doc:
    score = 0
    student_skills = []
    for skill in resume["skills"]:
        normalised_skill = skill.strip().lower()
        score += jd_skill_dict.get(normalised_skill,0)
        if normalised_skill in jd_skill_dict:
            student_skills.append(skill)

        

    scores.append({
        "ID": resume["id"],
        "Name": resume["name"],
        "Score": score,
        "Skills": student_skills
    })

print("\n")
print(skills_list)
scores.sort(key=lambda x: x["Score"], reverse=True)
for score in scores:
    print(score)