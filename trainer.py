import torch
import torch.optim as optim

def train_dtd_proxy(advisor, query_text, courses_metadata, epochs=100):
    query_vec, _, _ = advisor.get_internal_states(query_text)
    
    course_vectors = []
    labels = []
    
    print("[INFO] Preparing training data from 267 courses...")
    for course in courses_metadata:
        c_vec, _, _ = advisor.get_internal_states(course['neural_data']['cleaned_syllabus_text'])
        course_vectors.append(c_vec)
        
        sim = torch.cosine_similarity(query_vec, c_vec)
        labels.append(sim)

    X = torch.cat(course_vectors, dim=0) # [267, 1024]
    y = torch.cat(labels, dim=0).unsqueeze(1) # [267, 1]

    optimizer = optim.Adam(advisor.dtd_head.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    advisor.dtd_head.train()

    # 3. Training Loop
    print(f"[INFO] Training DTD Head for Query: '{query_text}'")
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = advisor.dtd_head(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")

    advisor.dtd_head.eval()
    print("[SUCCESS] DTD Head is now aligned with semantic space.")