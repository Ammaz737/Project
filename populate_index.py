import os
import time
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# 1. Setup
load_dotenv()

# API Keys Check
if not os.environ.get("PINECONE_API_KEY"):
    print("❌ Error: PINECONE_API_KEY not found in .env file")
    exit()

pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index_name = "fitness-chatbot-enhanced"
embed_model = SentenceTransformer('multi-qa-mpnet-base-dot-v1')
index = pc.Index(index_name)

# 2. VAST DATASET (Real Athlean-X Videos)
vast_data = [
    # --- SHOULDER & CHEST ---
    {
        "id": "VmB1G1K7vLI",
        "title": "Fix Bench Press Shoulder Pain",
        "thumbnail_url": "https://img.youtube.com/vi/VmB1G1K7vLI/0.jpg",
        "text": "Shoulder pain during bench press is often caused by lack of scapular retraction. You must pinch your shoulder blades back to create a stable base. Avoid flaring elbows out to 90 degrees; tuck them to 45 degrees. Warm up the rotator cuff with face pulls."
    },
    {
        "id": "IODxDxX7oi4",
        "title": "The Perfect Pushup - Do it Right!",
        "thumbnail_url": "https://img.youtube.com/vi/IODxDxX7oi4/0.jpg",
        "text": "For a perfect pushup, do not let your hips sag. Keep your core tight. Your elbows should not flare out; keep them tucked. Go all the way down until your chest touches the floor and push all the way up to full extension."
    },

    # --- BACK & POSTURE ---
    {
        "id": "2_eMk7r8kAA",
        "title": "Lower Back Pain Instant Relief",
        "thumbnail_url": "https://img.youtube.com/vi/2_eMk7r8kAA/0.jpg",
        "text": "Lower back pain is often caused by a tight QL (Quadratus Lumborum) muscle or weak glutes, not just tight hamstrings. Stop stretching hamstrings blindly. Use the QL Walk and Glute Bridge exercises to fix the root cause."
    },
    {
        "id": "LBdc2OKeW7k",
        "title": "Fix Hunchback Posture (Desk Workers)",
        "thumbnail_url": "https://img.youtube.com/vi/LBdc2OKeW7k/0.jpg",
        "text": "Sitting at a desk causes rounded shoulders (kyphosis). To fix this, you need to stretch the tight chest muscles (pec minor) and strengthen the weak upper back muscles (rhomboids and traps). Try the doorway stretch and face pulls."
    },

    # --- LEGS & KNEES ---
    {
        "id": "PIGCIvF_t9k",
        "title": "Fix Knee Pain (Squats & Running)",
        "thumbnail_url": "https://img.youtube.com/vi/PIGCIvF_t9k/0.jpg",
        "text": "Knee pain is often a hip problem. If your glute medius is weak, your femur collapses inward (valgus), causing knee pain. Strengthen your hips with clamshells and lateral band walks. Ensure your knees track over your toes during squats."
    },
    {
        "id": "GcNhfqTUafo",
        "title": "How to Squat Properly",
        "thumbnail_url": "https://img.youtube.com/vi/GcNhfqTUafo/0.jpg",
        "text": "The squat requires a straight bar path. Don't let your heels come off the ground. Brace your core (Valsalva maneuver) to protect your spine. Go to at least parallel depth. If you have butt wink, work on ankle mobility."
    },

    # --- ARMS (BICEPS/TRICEPS) ---
    {
        "id": "fIwp84d6WYE",
        "title": "Bicep Workout Mistakes",
        "thumbnail_url": "https://img.youtube.com/vi/fIwp84d6WYE/0.jpg",
        "text": "Stop swinging the weight during bicep curls. Keep your elbows locked at your sides. Focus on the eccentric (lowering) phase. To target the long head (peak), use close grip or drag curls. For the short head (width), use wide grip curls."
    },
    {
        "id": "6kcbd96V0vI",
        "title": "Triceps for Bigger Arms",
        "thumbnail_url": "https://img.youtube.com/vi/6kcbd96V0vI/0.jpg",
        "text": "The triceps make up 2/3 of your arm size. Don't just do kickbacks. You must train the long head of the triceps by getting your arm over your head (e.g., overhead extensions). Heavy close-grip bench press is also excellent for mass."
    },

    # --- ABS & SIX PACK ---
    {
        "id": "wLq5M8y3eT4",
        "title": "7 Minute Ab Workout",
        "thumbnail_url": "https://img.youtube.com/vi/wLq5M8y3eT4/0.jpg",
        "text": "To get a six pack, you must train the lower abs first because they are the weakest. Hanging leg raises are king. Don't rely on situps as they hurt the back. Nutrition is key; you cannot out-train a bad diet. Visible abs require low body fat."
    },

    # --- NUTRITION ---
    {
        "id": "2yDEQ3k0V88",
        "title": "The Perfect Muscle Building Diet",
        "thumbnail_url": "https://img.youtube.com/vi/2yDEQ3k0V88/0.jpg",
        "text": "For muscle growth, aim for about 0.8g to 1g of protein per pound of body weight. Don't fear carbs; they fuel workouts. Eat whole foods: lean meats, eggs, oats, and vegetables. Hydration is also critical for performance."
    },
    {
        "id": "0M_y87d3a8M",
        "title": "Fat Loss vs Muscle Gain",
        "thumbnail_url": "https://img.youtube.com/vi/0M_y87d3a8M/0.jpg",
        "text": "To lose fat, you must be in a caloric deficit. To gain muscle, a slight surplus helps. If you are a beginner, you can do both (body recomposition). Prioritize protein intake in both cases to spare muscle tissue while losing fat."
    }
]

print(f"🚀 Starting Upload of {len(vast_data)} Videos...")

vectors_to_upsert = []

for video in vast_data:
    print(f"Processing: {video['title']}...")
    
    # Generate Embedding
    embedding = embed_model.encode(video['text']).tolist()
    
    # Create Metadata
    metadata = {
        "video_id": video['id'],
        "title": video['title'],
        "content": video['text'],
        "thumbnail_url": video['thumbnail_url']
    }
    
    # Unique ID
    vector_id = f"{video['id']}_1 of 1"
    
    vectors_to_upsert.append((vector_id, embedding, metadata))

# Upload in batch
index.upsert(vectors=vectors_to_upsert)

print("\n✅ SUCCESS! All data uploaded to Pinecone.")
print("Waiting 5 seconds for consistency...")
time.sleep(5)
print("👉 Ab aap 'streamlit run interface.py' chala kar demo de sakte hain!")