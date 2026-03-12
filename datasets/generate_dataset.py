import os
import csv
import random
import pandas as pd

# Define the disease profiles
DISEASE_PROFILES = {
    "Influenza (Flu)": {
        "description": "A contagious viral infection of the respiratory tract characterized by rapid onset of fever, body aches, and fatigue.",
        "severity": ["Medium", "High"],
        "core_symptoms": ["fever", "chills", "dry cough", "sore throat", "runny nose", "muscle aches", "fatigue", "headache"],
        "secondary_symptoms": ["congestion", "sneezing", "loss of appetite", "sweating", "weakness"],
        "treatments": ["Rest", "Hydration", "Over-the-counter pain relievers", "Steam inhalation"],
        "preventive_measures": ["Annual flu vaccine", "Frequent handwashing", "Avoiding close contact with sick individuals", "Boosting immunity"],
        "medications": ["Oseltamivir (Tamiflu)", "Paracetamol", "Ibuprofen", "Decongestants"],
        "doctor_advice": "Consult a doctor if fever exceeds 102°F (38.9°C), or if you experience shortness of breath or persistent chest pain."
    },
    "COVID-19": {
        "description": "An infectious respiratory illness caused by the SARS-CoV-2 virus, ranging from mild symptoms to severe pneumonia.",
        "severity": ["Medium", "High", "Critical"],
        "core_symptoms": ["fever", "dry cough", "fatigue", "loss of taste", "loss of smell", "shortness of breath", "body aches"],
        "secondary_symptoms": ["sore throat", "headache", "congestion", "nausea", "diarrhea", "chills"],
        "treatments": ["Isolation", "Hydration", "Monitoring oxygen levels", "Symptomatic treatment"],
        "preventive_measures": ["Vaccination", "Wearing masks in crowded spaces", "Social distancing", "Hand hygiene"],
        "medications": ["Paxlovid", "Remdesivir", "Paracetamol", "Zinc and Vitamin C"],
        "doctor_advice": "Seek immediate emergency medical care if you experience trouble breathing, persistent pain or pressure in the chest, or new confusion."
    },
    "Diabetes (Type 2)": {
        "description": "A chronic metabolic condition characterized by high blood sugar levels due to insulin resistance.",
        "severity": ["Low", "Medium", "High"],
        "core_symptoms": ["increased thirst", "frequent urination", "extreme hunger", "unexplained weight loss", "fatigue", "blurry vision"],
        "secondary_symptoms": ["slow-healing sores", "frequent infections", "tingling in hands or feet", "dry skin"],
        "treatments": ["Healthy diet", "Regular physical exercise", "Weight monitoring", "Blood sugar tracking"],
        "preventive_measures": ["Maintaining a healthy weight", "Active lifestyle", "Reducing sugar and refined carb intake", "Regular health screening"],
        "medications": ["Metformin", "Glipizide", "Insulin therapy", "Empagliflozin"],
        "doctor_advice": "Schedule regular visits to monitor HbA1c levels, renal function, and perform routine eye and foot examinations."
    },
    "Malaria": {
        "description": "A life-threatening disease caused by Plasmodium parasites transmitted through the bites of infected female Anopheles mosquitoes.",
        "severity": ["High", "Critical"],
        "core_symptoms": ["high fever", "shaking chills", "profuse sweating", "headache", "nausea", "vomiting", "muscle pain"],
        "secondary_symptoms": ["diarrhea", "anemia", "jaundice", "abdominal pain", "extreme fatigue"],
        "treatments": ["Antimalarial therapy", "Hospitalization for severe cases", "Fluids administration", "Fever management"],
        "preventive_measures": ["Using mosquito nets", "Applying insect repellent", "Prophylactic medication", "Eliminating stagnant water"],
        "medications": ["Artemether-lumefantrine (Coartem)", "Chloroquine", "Quinine sulfate", "Primaquine"],
        "doctor_advice": "Malaria is a medical emergency. Seek immediate medical evaluation if you develop a fever after traveling to a malaria-endemic region."
    },
    "Hypertension": {
        "description": "A long-term medical condition in which the blood pressure in the arteries is persistently elevated, often asymptomatic.",
        "severity": ["Medium", "High", "Critical"],
        "core_symptoms": ["headache", "shortness of breath", "nosebleeds", "dizziness", "chest pain", "visual changes", "flushing"],
        "secondary_symptoms": ["fatigue", "irregular heartbeat", "buzzing in ears", "anxiety", "nausea"],
        "treatments": ["Low-sodium diet", "Regular aerobic exercise", "Limiting alcohol", "Stress management"],
        "preventive_measures": ["Regular blood pressure checks", "Balanced diet (DASH diet)", "Maintaining healthy BMI", "Restricting sodium intake"],
        "medications": ["Lisinopril", "Amlodipine", "Losartan", "Metoprolol"],
        "doctor_advice": "Regularly monitor blood pressure at home. Consult a physician for a target plan; seek emergency care if BP exceeds 180/120 mmHg."
    },
    "Asthma": {
        "description": "A chronic inflammatory disease of the airways causing periodic attacks of wheezing, shortness of breath, chest tightness, and coughing.",
        "severity": ["Medium", "High", "Critical"],
        "core_symptoms": ["wheezing", "shortness of breath", "chest tightness", "chronic cough", "difficulty speaking", "rapid breathing"],
        "secondary_symptoms": ["anxiety", "insomnia due to coughing", "throat irritation", "fatigue"],
        "treatments": ["Avoiding triggers", "Using spacer with inhaler", "Breathing exercises", "Asthma action plan"],
        "preventive_measures": ["Identifying and avoiding allergens (dust, pollen, mold)", "Pneumococcal and flu vaccinations", "No smoking"],
        "medications": ["Albuterol (rescue inhaler)", "Fluticasone (preventer)", "Montelukast", "Salmeterol"],
        "doctor_advice": "Keep a rescue inhaler nearby at all times. Seek immediate medical attention if rescue medication fails to provide relief during an attack."
    },
    "Migraine": {
        "description": "A neurological condition characterized by recurrent, moderate-to-severe throbbing headaches, often unilateral and accompanied by sensory disturbances.",
        "severity": ["Medium", "High"],
        "core_symptoms": ["throbbing headache", "one-sided head pain", "sensitivity to light", "sensitivity to sound", "nausea", "vomiting", "aura (visual disturbances)"],
        "secondary_symptoms": ["dizziness", "blurred vision", "neck stiffness", "fatigue", "difficulty concentrating"],
        "treatments": ["Resting in a dark, quiet room", "Cold compress on forehead", "Hydration", "Avoiding triggers (stress, specific foods)"],
        "preventive_measures": ["Maintaining regular sleep cycles", "Stress reduction techniques", "Tracking triggers in a headache diary", "Regular meals"],
        "medications": ["Sumatriptan", "Ibuprofen", "Acetaminophen", "Propranolol (preventative)", "Topiramate"],
        "doctor_advice": "Consult a neurologist if headaches increase in frequency, or if you experience sudden, severe head pain ('thunderclap' headache)."
    },
    "Gastroenteritis (Food Poisoning)": {
        "description": "Inflammation of the stomach and intestines, typically resulting from bacterial or viral infection, leading to vomiting and diarrhea.",
        "severity": ["Low", "Medium", "High"],
        "core_symptoms": ["watery diarrhea", "stomach cramps", "nausea", "vomiting", "low-grade fever", "loss of appetite"],
        "secondary_symptoms": ["headache", "dehydration", "weakness", "muscle aches", "dry mouth"],
        "treatments": ["Oral rehydration solutions (ORS)", "Bland diet (BRAT diet: bananas, rice, applesauce, toast)", "Adequate rest"],
        "preventive_measures": ["Proper food hygiene", "Washing hands before eating", "Drinking clean, purified water", "Thoroughly cooking meat and eggs"],
        "medications": ["Loperamide (Imodium - use with caution)", "Ondansetron (for nausea)", "Probiotics", "Electrolyte powders"],
        "doctor_advice": "Seek medical attention if you cannot keep fluids down for 24 hours, have bloody stools, or show signs of severe dehydration (extreme thirst, no urination)."
    },
    "Tuberculosis (TB)": {
        "description": "A serious infectious disease caused by Mycobacterium tuberculosis that primarily affects the lungs but can spread to other organs.",
        "severity": ["High", "Critical"],
        "core_symptoms": ["persistent cough for 3+ weeks", "coughing up blood", "chest pain", "unexplained weight loss", "night sweats", "fever", "fatigue"],
        "secondary_symptoms": ["chills", "loss of appetite", "weakness", "shortness of breath"],
        "treatments": ["Long-term combination antibiotic course", "Isolation during the infectious stage", "Nutritional support", "Directly Observed Therapy (DOTS)"],
        "preventive_measures": ["BCG vaccine (in endemic areas)", "Adequate ventilation in living spaces", "Screening high-risk contacts", "Cough etiquette"],
        "medications": ["Isoniazid", "Rifampin", "Pyrazinamide", "Ethambutol"],
        "doctor_advice": "Strict adherence to the medication regimen is mandatory to prevent drug-resistant TB. Complete the full course even if symptoms resolve."
    },
    "Depression": {
        "description": "A mood disorder causing a persistent feeling of sadness, loss of interest, and functional impairment in daily activities.",
        "severity": ["Low", "Medium", "High"],
        "core_symptoms": ["persistent sadness", "loss of interest in activities", "insomnia or hypersomnia", "fatigue", "feelings of worthlessness", "difficulty concentrating", "appetite changes"],
        "secondary_symptoms": ["anxiety", "irritability", "unexplained physical pain", "social withdrawal", "slowness of movement"],
        "treatments": ["Psychotherapy (CBT)", "Regular exercise", "Mindfulness and meditation", "Support groups", "Establishing a daily routine"],
        "preventive_measures": ["Maintaining strong social connections", "Stress management", "Adequate sleep hygiene", "Limiting alcohol and substances"],
        "medications": ["Sertraline (Zoloft)", "Escitalopram (Lexapro)", "Fluoxetine (Prozac)", "Duloxetine"],
        "doctor_advice": "Consult a psychiatrist or licensed therapist. If you or someone you know is experiencing thoughts of self-harm, seek immediate crisis intervention services."
    },
    "Urinary Tract Infection (UTI)": {
        "description": "An infection in any part of the urinary system, most commonly involving the bladder and the urethra, caused by bacteria.",
        "severity": ["Low", "Medium", "High"],
        "core_symptoms": ["burning sensation during urination", "strong persistent urge to urinate", "passing frequent small amounts of urine", "cloudy urine", "strong-smelling urine", "pelvic pain"],
        "secondary_symptoms": ["blood in urine (pink or red)", "low fever", "fatigue", "mild lower back ache"],
        "treatments": ["Antibiotic course", "Increased fluid intake", "Avoiding bladder irritants (coffee, alcohol)", "Applying heating pad to abdomen"],
        "preventive_measures": ["Wiping from front to back", "Drinking plenty of water", "Urinating soon after intercourse", "Avoiding irritating feminine products"],
        "medications": ["Nitrofurantoin", "Trimethoprim-sulfamethoxazole (Bactrim)", "Ciprofloxacin", "Phenazopyridine (for pain relief)"],
        "doctor_advice": "Complete the entire prescribed antibiotic course. Consult a doctor immediately if you develop high fever, chills, back pain, or vomiting, which may indicate a kidney infection."
    },
    "Appendicitis": {
        "description": "An acute inflammation of the appendix, typically requiring surgical removal due to the risk of rupture.",
        "severity": ["High", "Critical"],
        "core_symptoms": ["sudden pain starting near the navel and shifting to lower right abdomen", "pain that worsens with coughing or walking", "nausea", "vomiting", "loss of appetite", "low-grade fever"],
        "secondary_symptoms": ["abdominal bloating", "constipation or diarrhea", "inability to pass gas"],
        "treatments": ["Surgical removal of the appendix (appendectomy)", "Intravenous antibiotics", "Intravenous fluids", "Pain management"],
        "preventive_measures": ["No specific prevention, but a high-fiber diet rich in fruits, vegetables, and whole grains may help reduce risk."],
        "medications": ["Ceftriaxone (IV)", "Metronidazole (IV)", "Analgesics (pain relief)"],
        "doctor_advice": "Appendicitis is a surgical emergency. Do not eat, drink, or use laxatives or heating pads, which can cause the appendix to rupture. Go to the nearest emergency room immediately."
    },
    "Rheumatoid Arthritis": {
        "description": "A chronic autoimmune disorder that primarily affects joints, causing painful swelling, stiffness, and potential joint deformity.",
        "severity": ["Medium", "High"],
        "core_symptoms": ["tender warm swollen joints", "joint stiffness worse in mornings", "fatigue", "fever", "loss of appetite", "symmetrical joint pain (both wrists, etc.)"],
        "secondary_symptoms": ["dry eyes and mouth", "nodules under the skin", "muscle weakness", "weight loss"],
        "treatments": ["Physical therapy", "Low-impact exercises (swimming)", "Joint protection techniques", "Balanced nutrition"],
        "preventive_measures": ["No prevention for autoimmune triggers, but quitting smoking and maintaining a healthy weight can slow progression and reduce joint stress."],
        "medications": ["Methotrexate", "Adalimumab (Humira)", "Ibuprofen", "Prednisone (corticosteroid)"],
        "doctor_advice": "Early diagnosis and aggressive treatment by a rheumatologist are crucial to limit joint damage and preserve mobility."
    },
    "Hyperthyroidism": {
        "description": "A condition in which the thyroid gland produces an excess of the hormone thyroxine, accelerating the body's metabolism.",
        "severity": ["Medium", "High"],
        "core_symptoms": ["unintentional weight loss", "rapid heartbeat (tachycardia)", "irregular heartbeat", "increased appetite", "nervousness and anxiety", "tremor in hands", "sweating", "heat intolerance"],
        "secondary_symptoms": ["changes in menstrual patterns", "fatigue", "muscle weakness", "difficulty sleeping", "thinning skin", "fine brittle hair"],
        "treatments": ["Radioactive iodine therapy", "Surgical removal of part of the thyroid", "Dietary adjustments (monitoring iodine intake)"],
        "preventive_measures": ["Regular thyroid panel testing if family history exists; avoiding excessive intake of iodine-rich foods like kelp."],
        "medications": ["Methimazole", "Propylthiouracil", "Propranolol (beta-blocker for heart rate control)"],
        "doctor_advice": "Consult an endocrinologist. Regular blood monitoring of TSH, Free T3, and Free T4 is essential to adjust medication doses."
    },
    "Allergy (Allergic Rhinitis)": {
        "description": "An allergic response to outdoor or indoor allergens, such as pollen, dust mites, or pet dander, causing nasal irritation.",
        "severity": ["Low", "Medium"],
        "core_symptoms": ["sneezing", "runny nose", "stuffy nose (congestion)", "itchy watery eyes", "itchy nose or throat", "postnasal drip", "fatigue"],
        "secondary_symptoms": ["coughing", "dark circles under the eyes", "headache", "mild sore throat"],
        "treatments": ["Avoiding known allergens", "Nasal saline rinses", "Using HEPA air filters", "Keeping windows closed during high pollen seasons"],
        "preventive_measures": ["Regular washing of bedding in hot water", "Reducing indoor humidity", "Quitting smoking and avoiding secondhand smoke"],
        "medications": ["Cetirizine (Zyrtec)", "Fluticasone nasal spray (Flonase)", "Montelukast", "Fexofenadine (Allegra)"],
        "doctor_advice": "Consult an allergist for testing if symptoms are persistent. Allergy shots (immunotherapy) may provide long-term desensitization."
    }
}

def clean_text_list(items):
    return ", ".join(items)

def generate_patient_symptom_text(core_symptoms, secondary_symptoms):
    """
    Simulates a natural language patient expression or clean symptom list.
    """
    # Select a subset of symptoms
    num_core = random.randint(2, min(len(core_symptoms), 5))
    num_sec = random.randint(1, min(len(secondary_symptoms), 3))
    
    selected_core = random.sample(core_symptoms, num_core)
    selected_sec = random.sample(secondary_symptoms, num_sec)
    
    all_symptoms = selected_core + selected_sec
    random.shuffle(all_symptoms)
    
    # 40% chance of returning a clean comma-separated list
    # 60% chance of returning natural language description
    format_type = random.random()
    if format_type < 0.4:
        return ", ".join(all_symptoms)
    elif format_type < 0.7:
        phrases = [
            f"I have a {all_symptoms[0]}, feeling {all_symptoms[1]}, and experiencing {all_symptoms[2]}.",
            f"Suffering from {all_symptoms[0]} and {all_symptoms[1]}. Also noticed {all_symptoms[2]} recently.",
            f"Been feeling sick with {all_symptoms[0]}, {all_symptoms[1]}, and a bit of {all_symptoms[2]}.",
            f"Persistent {all_symptoms[0]} and {all_symptoms[1]}, plus {all_symptoms[2]}."
        ]
        text = random.choice(phrases)
        if len(all_symptoms) > 3:
            text += f" Also experiencing {', '.join(all_symptoms[3:])}."
        return text
    else:
        # Just simple combination
        text = f"Experiencing {all_symptoms[0]}. It is accompanied by {all_symptoms[1]} and {all_symptoms[2]}"
        if len(all_symptoms) > 3:
            text += f", along with {', '.join(all_symptoms[3:-1])} and {all_symptoms[-1]}"
        text += "."
        return text

def main():
    print("Initializing dataset generation...")
    os.makedirs("datasets", exist_ok=True)
    
    output_file = os.path.join("datasets", "clinical_records.csv")
    records_count = 0
    target_count = 1550 # target over 1500 records
    
    diseases = list(DISEASE_PROFILES.keys())
    
    with open(output_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "symptoms", 
            "disease_name", 
            "disease_description", 
            "severity_level", 
            "recommended_treatments", 
            "preventive_measures", 
            "medication_info", 
            "doctor_advice"
        ])
        
        # Loop until target is met
        while records_count < target_count:
            for disease_name in diseases:
                profile = DISEASE_PROFILES[disease_name]
                
                symptoms_text = generate_patient_symptom_text(profile["core_symptoms"], profile["secondary_symptoms"])
                severity = random.choice(profile["severity"])
                
                # Format list properties
                treatments = clean_text_list(profile["treatments"])
                preventive = clean_text_list(profile["preventive_measures"])
                medications = clean_text_list(profile["medications"])
                
                # Write record
                writer.writerow([
                    symptoms_text,
                    disease_name,
                    profile["description"],
                    severity,
                    treatments,
                    preventive,
                    medications,
                    profile["doctor_advice"]
                ])
                
                records_count += 1
                if records_count >= target_count:
                    break
                    
    print(f"Dataset generation complete! Generated {records_count} clinical records at '{output_file}'.")

if __name__ == "__main__":
    main()
