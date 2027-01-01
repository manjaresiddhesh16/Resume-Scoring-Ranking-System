jd_skills = {}

jd_skills.update({"java":1, "python":1, "data structures":2})

print(jd_skills)

res_skills = ["Java", "c++", "sql", "rust"]

score = 0

for skill in res_skills:
    score += jd_skills.get(skill.strip().lower(), 0)

print(score)