"""
Simplified RAG Engine - No Dependencies
"""

import json
import os

class MaintenanceKnowledgeBase:
    def __init__(self):
        self.documents = []
        self.metadata_path = "models/embeddings/metadata.json"
        if os.path.exists(self.metadata_path):
            self.load_knowledge_base()
        else:
            self.initialize_knowledge_base()
    
    def initialize_knowledge_base(self):
        default_guidelines = """
1. PUMP MAINTENANCE: Check pressure 45-50 PSI, vibration <3.5 Hz, temp <75C
2. COMPRESSOR: Discharge temp <120C, clean filters every 50 hours
3. MOTOR: Check insulation resistance, monitor bearing temperature
4. BEARING: Replace if temp >80C or vibration >3 Hz
5. FAILURE INDICATORS: Temp +20C, vibration +50%, pressure deviation >15%
6. EMERGENCY: Stop if temp >100C, check safety devices
7. ACTIONS: 0.0-0.3 monitor, 0.3-0.6 inspect, 0.6-0.8 order parts, 0.8-1.0 stop
8. SEASONAL: Spring filters, Summer cooling, Fall prep, Winter heating
        """
        docs = [line.strip() for line in default_guidelines.split('\n') if line.strip()]
        self.documents.extend(docs)
        print(f"? Added {len(docs)} documents")
        self.save_knowledge_base()
    
    def search(self, query, top_k=3):
        results = []
        for doc in self.documents:
            matches = sum(1 for word in query.lower().split() if word in doc.lower())
            if matches > 0:
                results.append({'text': doc, 'relevance': matches})
        results.sort(key=lambda x: x['relevance'], reverse=True)
        return results[:top_k]
    
    def save_knowledge_base(self):
        os.makedirs("models/embeddings", exist_ok=True)
        with open(self.metadata_path, 'w') as f:
            json.dump({'documents': self.documents, 'count': len(self.documents)}, f)
        print(f"? Knowledge base saved")
    
    def load_knowledge_base(self):
        try:
            with open(self.metadata_path, 'r') as f:
                data = json.load(f)
            self.documents = data['documents']
            print(f"? Knowledge base loaded")
            return True
        except:
            return False

class MaintenanceCopilot:
    def __init__(self):
        self.knowledge_base = MaintenanceKnowledgeBase()
    
    def get_recommendation(self, machine_id, failure_probability, sensor_data=None, anomalies=None):
        context = f"Machine {machine_id} failure {failure_probability}"
        relevant_docs = self.knowledge_base.search(context)
        
        if failure_probability > 0.8:
            status = "EMERGENCY - Immediate service required"
        elif failure_probability > 0.6:
            status = "CRITICAL - Order parts, plan urgent service"
        elif failure_probability > 0.3:
            status = "WARNING - Schedule maintenance"
        else:
            status = "NORMAL - Continue monitoring"
        
        return {
            'machine_id': machine_id,
            'status': status,
            'failure_probability': failure_probability,
            'guidance': [doc['text'] for doc in relevant_docs[:3]]
        }

if __name__ == "__main__":
    print("?? Initializing Maintenance Copilot...\n")
    copilot = MaintenanceCopilot()
    
    print("=" * 60)
    print("TEST: Normal Operation")
    print("=" * 60)
    rec = copilot.get_recommendation("PUMP_001", 0.15)
    print(f"\n?? Machine: {rec['machine_id']}")
    print(f"?? Status: {rec['status']}")
    print(f"? Failure Risk: {rec['failure_probability']:.0%}")
    print(f"\n?? Relevant Guidelines:")
    for i, doc in enumerate(rec['guidance'], 1):
        print(f"  {i}. {doc}")
    
    print("\n" + "=" * 60)
    print("TEST: Critical State")
    print("=" * 60)
    rec = copilot.get_recommendation("PUMP_002", 0.85)
    print(f"\n?? Machine: {rec['machine_id']}")
    print(f"?? Status: {rec['status']}")
    print(f"? Failure Risk: {rec['failure_probability']:.0%}")
    
    print("\n? Copilot Ready!")
