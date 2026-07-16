const getPrediction = async (data) => {
    const url = process.env.API_URL || 'http://localhost:8080/predict';
    try {
        const response = await fetch(url, {
            method: 'POST',
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        return await response.json();
    } catch (error) {
        // SECURITY: Handling HTTP errors safely without leaking sensitive information
        console.error('Prediction request failed');
        return { error: 'An error occurred during prediction' };
    }
};
