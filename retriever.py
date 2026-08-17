import json
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class CalmAIRetriever:
    def __init__(self, knowledge_base_path="knowledge_base.json"):
        self.knowledge_base_path = knowledge_base_path
        self.documents = self.load_knowledge_base()

        self.search_texts = [
            self.build_search_text(item)
            for item in self.documents
        ]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english"
        )

        self.document_vectors = self.vectorizer.fit_transform(self.search_texts)

    def load_knowledge_base(self):
        if not os.path.exists(self.knowledge_base_path):
            raise FileNotFoundError(
                f"Could not find {self.knowledge_base_path}. "
                "Make sure knowledge_base.json is in the same folder as retriever.py."
            )

        with open(self.knowledge_base_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def clean_text(self, text):
        text = text.lower().strip()
        text = text.replace("_", " ")
        text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def build_search_text(self, item):
        item_id = item.get("id", "")
        title = item.get("title", "")
        tags = " ".join(item.get("tags", []))
        text = item.get("text", "")

        # Include ID, title, tags, and text.
        # Tags are repeated slightly because they are important for retrieval.
        return f"{item_id} {title} {tags} {tags} {text}"

    def build_query(self, user_message, emotion=None, intent=None, trigger=None):
        query_parts = [user_message]

        if emotion:
            query_parts.append(f"emotion {emotion}")
            query_parts.append(self.clean_text(emotion))

        if intent:
            query_parts.append(f"intent {intent}")
            query_parts.append(self.clean_text(intent))

        if trigger:
            query_parts.append(f"trigger {trigger}")
            query_parts.append(self.clean_text(trigger))

        return " ".join(query_parts)

    def apply_metadata_boost(self, item, base_score, emotion=None, intent=None, trigger=None):
        """
        Adds small explainable boosts when trigger/intent clearly matches
        a knowledge-base category.

        This helps cases like:
        trigger = work_conflict
        retrieve = Work conflict support
        """
        score = base_score

        item_id = self.clean_text(item.get("id", ""))
        title = self.clean_text(item.get("title", ""))
        tags = [self.clean_text(tag) for tag in item.get("tags", [])]

        clean_intent = self.clean_text(intent or "")
        clean_trigger = self.clean_text(trigger or "")
        clean_emotion = self.clean_text(emotion or "")

        searchable_metadata = " ".join([item_id, title] + tags)

        if clean_trigger and clean_trigger in searchable_metadata:
            score += 0.25

        if clean_intent and clean_intent in searchable_metadata:
            score += 0.20

        if clean_emotion and clean_emotion in searchable_metadata:
            score += 0.10

        return score

    def retrieve(self, user_message, emotion=None, intent=None, trigger=None, top_k=2):
        query = self.build_query(
            user_message=user_message,
            emotion=emotion,
            intent=intent,
            trigger=trigger
        )

        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.document_vectors).flatten()

        scored_results = []

        for index, item in enumerate(self.documents):
            base_score = float(similarities[index])

            final_score = self.apply_metadata_boost(
                item=item,
                base_score=base_score,
                emotion=emotion,
                intent=intent,
                trigger=trigger
            )

            scored_results.append({
                "id": item.get("id"),
                "title": item.get("title"),
                "text": item.get("text"),
                "score": round(final_score, 3),
                "base_score": round(base_score, 3)
            })

        scored_results = sorted(
            scored_results,
            key=lambda result: result["score"],
            reverse=True
        )

        return scored_results[:top_k]

    def retrieve_guidance(self, user_message, emotion=None, intent=None, trigger=None, top_k=2):
        results = self.retrieve(
            user_message=user_message,
            emotion=emotion,
            intent=intent,
            trigger=trigger,
            top_k=top_k
        )

        guidance_parts = [
            result["text"]
            for result in results
            if result["score"] > 0
        ]

        guidance = " ".join(guidance_parts)

        return guidance, results


if __name__ == "__main__":
    retriever = CalmAIRetriever()

    test_cases = [
        {
            "message": "I am so angry I cannot calm down",
            "emotion": "high_anger",
            "intent": "emotion_message",
            "trigger": "general"
        },
        {
            "message": "My colleague complained about me",
            "emotion": "anger",
            "intent": "emotion_message",
            "trigger": "work_conflict"
        },
        {
            "message": "I just want to sleep",
            "emotion": "sadness",
            "intent": "sleep_support",
            "trigger": "general"
        },
        {
            "message": "You are giving me nonsense answers",
            "emotion": "anger",
            "intent": "bot_frustration",
            "trigger": "bot_frustration"
        },
        {
            "message": "I feel sad and exhausted",
            "emotion": "sadness",
            "intent": "emotion_message",
            "trigger": "general"
        }
    ]

    for case in test_cases:
        print("\nUser message:", case["message"])

        guidance, results = retriever.retrieve_guidance(
            user_message=case["message"],
            emotion=case["emotion"],
            intent=case["intent"],
            trigger=case["trigger"],
            top_k=2
        )

        print("Retrieved:")
        for result in results:
            print(
                f"- {result['title']} | score: {result['score']} "
                f"| base score: {result['base_score']}"
            )