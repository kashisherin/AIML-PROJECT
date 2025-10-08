# ---------------------------------------
# System Flowchart for Real Estate Price Prediction
# ---------------------------------------

from graphviz import Digraph

# Create a directed graph
flow = Digraph("Real_Estate_Price_Prediction", format="png")
flow.attr(rankdir="TB", size="8,10")

# Define nodes
flow.attr("node", shape="rectangle", style="rounded,filled", fillcolor="#E8F6F3", color="#16A085")
flow.node("A", "Start")
flow.node("B", "Data Collection\n(Indian Housing Dataset)")
flow.node("C", "Data Preprocessing\n(Missing Values, Encoding, Scaling)")
flow.node("D", "Feature Engineering\n(Create Price per Sqft, etc.)")
flow.node("E", "Model Selection & Training\n(Linear, RF, Gradient Boosting)")
flow.node("F", "Model Evaluation\n(MAE, RMSE, R² Score)")
flow.node("G", "Model Deployment\n(Streamlit Web App)")
flow.node("H", "User Input\n(Location, Size, BHK, etc.)")
flow.node("I", "Price Prediction\n(Output in ₹)")
flow.node("J", "End")

# Define edges (flow connections)
flow.edge("A", "B")
flow.edge("B", "C")
flow.edge("C", "D")
flow.edge("D", "E")
flow.edge("E", "F")
flow.edge("F", "G")
flow.edge("G", "H")
flow.edge("H", "I")
flow.edge("I", "J")

# Save and render flowchart
flow.render("System_Flowchart_Real_Estate_Prediction", view=True)
print("✅ System Flowchart generated successfully!")
