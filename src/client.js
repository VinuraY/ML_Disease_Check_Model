const getPrediction = async (data) => {
    const url = process.env.API_URL || 'http://localhost:8080/predict';
    try {
        const response = await fetch(url, {
            method: 'POST',
            body: JSON.stringify(data),
            headers: { 'Content-Type': 'application/json' }
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        return await response.json();
    } catch (error) {
        console.error('Prediction request failed');
        return { error: 'An error occurred while fetching the prediction' };
    }
};
